"""Latent-truth model of report-derived labels (AMENDMENT-009).

The registered estimator answers "how often is a finding truly present when its report is in
state s" and trains the image head on that number. This module models the other direction, how
a report state is produced from the truth, and uses it in three ways.

1. Theory. If the report state depends on the truth only (class-conditional reporting), a head
   trained on any fixed number per state predicts a straight line in the true probability,
   q = B + A p. `compression` gives A and B, so the registered arms can differ in calibration
   but not in ranking.
2. Forward training. `fit_forward` trains the registered head on the likelihood of the observed
   report state, so its output estimates the truth probability itself.
3. Reporting style. `StyleEmissions` lets the chance that a finding goes unmentioned depend on
   how thorough the report is and on the site's habit of mentioning that finding.

Emissions are always fitted on outer-training expert studies only. The style covariates use the
report states of all studies, which carry no expert information.
"""
import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr
from torch import nn

from .constants import FINDINGS, STATES
from .metrics import evaluate, expected_calibration_error
from .noise_robust import compare, load_comparison, summary
from .reliability import PooledReliability
from .training import SlotHead, predict

CONCENTRATION = 8.0        # the registered pooling strength, reused for every pooled quantity here
RIDGE = 1.0                # penalty on finding deviations and style slopes of the mention model
SLOPE_FLOOR = 0.05         # smallest compression slope that is divided out
UNMENTIONED = STATES.index('unmentioned')
PRESENT = STATES.index('present')
NEW_ARMS = ('forward', 'forward_style')
TOP_SIZES = (10, 20, 40)


def _check(states, gold):
    states, gold = np.asarray(states), np.asarray(gold, float)
    if states.shape != gold.shape or states.ndim != 2 or states.shape[1] != 12:
        raise ValueError('Expected matching N x 12 states and expert labels')
    if not np.isin(states, range(4)).all() or not np.isin(gold, [0, 1]).all():
        raise ValueError('Emissions need complete binary expert labels and valid states')
    return states.astype(int), gold.astype(int)


def class_emissions(states, gold, concentration=CONCENTRATION):
    """e[finding, truth, state]: chance of each report state given the truth, pooled across findings."""
    states, gold = _check(states, gold)
    counts = np.zeros((12, 2, 4))
    for finding in range(12):
        for truth in (0, 1):
            counts[finding, truth] = np.bincount(states[gold[:, finding] == truth, finding], minlength=4)
    total = counts.sum(0)
    shared = (total + .5) / (total.sum(1, keepdims=True) + 2)   # Jeffreys-smoothed, all findings together
    return (concentration * shared[None] + counts) / (concentration + counts.sum(2, keepdims=True))


def prevalence(gold, concentration=CONCENTRATION):
    gold = np.asarray(gold, float)
    shared = (gold.sum() + .5) / (gold.size + 1)
    return (gold.sum(0) + concentration * shared) / (len(gold) + concentration)


def thoroughness(states):
    """Empirical log-odds that the same report mentions each of the other eleven findings."""
    mentioned = np.asarray(states) != UNMENTIONED
    others = mentioned.sum(1, keepdims=True) - mentioned
    return np.log((others + .5) / (11 - others + .5))


def site_habit(states, sites, concentration=CONCENTRATION):
    """Log-odds that a study's site mentions each finding, leaving the study out, relative to all reports."""
    mentioned = (np.asarray(states) != UNMENTIONED).astype(float); sites = np.asarray(sites)
    if len(sites) != len(mentioned):
        raise ValueError('One site is required per study')
    overall = np.clip(mentioned.mean(0), 1e-3, 1 - 1e-3); habit = np.zeros_like(mentioned)
    for site in np.unique(sites):
        rows = sites == site
        rate = (mentioned[rows].sum(0)[None] - mentioned[rows] + concentration * overall) / (rows.sum() - 1 + concentration)
        habit[rows] = logit(rate) - logit(overall)
    return habit


def ridge_logistic(design, outcome, penalty):
    """Penalised maximum likelihood; `penalty` holds one ridge weight per column."""
    design, outcome, penalty = np.asarray(design, float), np.asarray(outcome, float), np.asarray(penalty, float)

    def objective(theta):
        z = design @ theta
        return (np.logaddexp(0, z).sum() - outcome @ z + .5 * (penalty * theta ** 2).sum(),
                design.T @ (expit(z) - outcome) + penalty * theta)
    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B')
    if not np.isfinite(result.x).all():
        raise ValueError('Logistic fit did not produce finite coefficients')
    return result.x


@dataclass
class StyleEmissions:
    """Emissions whose chance of a mention depends on report thoroughness and site habit."""
    ridge: float = RIDGE
    concentration: float = CONCENTRATION

    @staticmethod
    def _design(finding, truth, thorough, habit):
        design = np.zeros((len(finding), 30)); rows = np.arange(len(finding))
        design[rows, truth] = 1                       # class intercepts
        design[rows, 2 + finding * 2 + truth] = 1     # finding deviation within the class
        design[rows, 26 + truth] = thorough           # thoroughness slope per class
        design[rows, 28 + truth] = habit              # habit slope per class
        return design

    def fit(self, states, gold, thorough, habit):
        states, gold = _check(states, gold)
        finding = np.tile(np.arange(12), len(states))
        penalty = np.r_[np.full(2, 1e-6), np.full(28, self.ridge)]
        self.theta_ = ridge_logistic(self._design(finding, gold.ravel(), np.asarray(thorough).ravel(), np.asarray(habit).ravel()),
                                     (states != UNMENTIONED).ravel(), penalty)
        counts = np.zeros((12, 2, 3))
        for f in range(12):
            for truth in (0, 1):
                seen = states[(gold[:, f] == truth) & (states[:, f] != UNMENTIONED), f]
                counts[f, truth] = np.bincount(seen, minlength=3)
        total = counts.sum(0)
        shared = (total + .5) / (total.sum(1, keepdims=True) + 1.5)
        self.given_mention_ = (self.concentration * shared[None] + counts) / (self.concentration + counts.sum(2, keepdims=True))
        return self

    def mention_probability(self, thorough, habit):
        """N x 12 x 2 chance that the finding is mentioned when it is absent (index 0) and present (index 1)."""
        thorough, habit = np.asarray(thorough, float), np.asarray(habit, float)
        finding = np.tile(np.arange(12), len(thorough)); output = np.zeros(thorough.shape + (2,))
        for truth in (0, 1):
            design = self._design(finding, np.full(len(finding), truth), thorough.ravel(), habit.ravel())
            output[..., truth] = expit(design @ self.theta_).reshape(thorough.shape)
        return output

    def likelihoods(self, states, thorough, habit):
        states = np.asarray(states).astype(int); mention = self.mention_probability(thorough, habit)
        stated = self.given_mention_[np.arange(12)[None, :], :, np.minimum(states, 2)]   # N x 12 x 2
        return np.where((states == UNMENTIONED)[..., None], 1 - mention, mention * stated)

    def coefficients(self):
        return dict(class_intercept=dict(absent=float(self.theta_[0]), present=float(self.theta_[1])),
                    thoroughness_slope=dict(absent=float(self.theta_[26]), present=float(self.theta_[27])),
                    habit_slope=dict(absent=float(self.theta_[28]), present=float(self.theta_[29])))


def class_likelihoods(emissions, states):
    """N x 12 x 2 chance of each observed state when the finding is absent (index 0) and present (index 1)."""
    states = np.asarray(states).astype(int)
    return emissions[np.arange(12)[None, :], :, states]


def posterior(prior, like):
    """Chance the finding is truly present given a prior (prevalence or image probability) and the report."""
    present = prior * like[..., 1]
    return present / (present + (1 - prior) * like[..., 0])


def compression(target, emissions):
    """Slope A and offset B of q = B + A p for a head trained on `target[finding, state]`."""
    return (target * (emissions[:, 1] - emissions[:, 0])).sum(1), (target * emissions[:, 0]).sum(1)


BINARY_TARGET = np.tile((np.arange(4) == PRESENT).astype(float), (12, 1))


def decompress(q, slope, offset):
    """Divide the straight line out of a prediction; slopes below the floor are not trusted."""
    return np.clip((q - offset) / np.maximum(slope, SLOPE_FLOOR), 1e-3, 1 - 1e-3)


def fit_forward(x, mask, like, epochs=30, seed=2026, batch_size=32, lr=1e-3, device='cpu'):
    """Train the registered head on the likelihood of each observed report state.

    Seeding, initialisation, optimizer and batch order are those of `training.fit_head`; only the loss differs.
    """
    if x.ndim != 3 or x.shape[1] != 6 or mask.shape != x.shape[:2] or like.shape != (len(x), 12, 2):
        raise ValueError('Invalid feature/likelihood shapes')
    if not mask.any(1).all() or not np.isfinite(x).all() or not np.isfinite(like).all():
        raise ValueError('Missing image slots or non-finite training values')
    if (like < 0).any() or (like > 1).any() or (like.sum(-1) <= 0).any() or epochs < 1:
        raise ValueError('Likelihoods must be probabilities and not both zero')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = SlotHead(x.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    log_like = np.log(np.clip(like, 1e-12, 1)).astype(np.float32)
    tensors = [torch.as_tensor(a) for a in (x, mask, log_like[..., 1], log_like[..., 0])]
    generator = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*tensors), batch_size=batch_size, shuffle=True, generator=generator)
    history = []; log_sigmoid = nn.functional.logsigmoid
    for epoch in range(epochs):
        model.train(); losses = []
        for features, available, present, absent in loader:
            features, available, present, absent = [a.to(device) for a in (features, available, present, absent)]
            logits = model(features, available)
            loss = -torch.logsumexp(torch.stack([present + log_sigmoid(logits), absent + log_sigmoid(-logits)]), 0).mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step(); losses.append(float(loss.detach().cpu()))
        history.append(float(np.mean(losses)))
    return model, history


def calibration_line(truth, probability):
    """Logistic recalibration truth ~ intercept + slope * logit(probability); a slope above 1 means under-confident."""
    truth = np.asarray(truth, float).ravel(); z = logit(np.clip(np.asarray(probability, float).ravel(), 1e-6, 1 - 1e-6))
    theta = ridge_logistic(np.column_stack([np.ones_like(z), z]), truth, np.full(2, 1e-8))
    return dict(slope=float(theta[1]), intercept=float(theta[0]))


def stratified_concordance(truth, score, strata):
    """Chance that a truly present cell outranks a truly absent cell of the same stratum (ties count half)."""
    truth, score, strata = (np.asarray(a).ravel() for a in (truth, score, strata))
    keep = np.isfinite(score) & np.isfinite(truth); truth, score, strata = truth[keep], score[keep], strata[keep]
    concordant = pairs = 0.0
    for key in np.unique(strata):
        rows = strata == key; positive = truth[rows] == 1
        n1, n0 = int(positive.sum()), int((~positive).sum())
        if n1 and n0:
            concordant += rankdata(score[rows])[positive].sum() - n1 * (n1 + 1) / 2; pairs += n1 * n0
    return dict(concordance=float(concordant / pairs) if pairs else None, pairs=int(pairs))


def expected_top_hits(truth, score, sizes=TOP_SIZES):
    """Truly positive cells among the top-k scores, averaging over the order of tied scores."""
    truth, score = np.asarray(truth, float), np.asarray(score, float); output = {}
    values = np.unique(score)[::-1]
    for size in sizes:
        if size > len(score):
            continue
        hits = 0.0; taken = 0
        for value in values:
            tied = score == value; room = size - taken
            if room <= 0:
                break
            hits += truth[tied].sum() * min(1.0, room / tied.sum()); taken += int(tied.sum())
        output[str(size)] = float(hits)
    return output


def group_interval(statistic, groups, iterations=1000, seed=2026):
    """95% percentile interval of statistic(row_index) over resampled connected groups."""
    groups = np.asarray(groups); unique = np.unique(groups); members = [np.flatnonzero(groups == g) for g in unique]
    rng = np.random.default_rng(seed); draws = []
    for _ in range(iterations):
        value = statistic(np.concatenate([members[i] for i in rng.integers(0, len(unique), len(unique))]))
        if value is not None and np.isfinite(value):
            draws.append(value)
    return np.quantile(draws, [.025, .975]).tolist() if draws else None


def stored_out_of_fold(root, arm, seeds, data):
    """Out-of-fold predictions for every study from the saved heads of a registered arm."""
    from .external_validation import load_head
    output = np.full((len(seeds),) + data['gold'].shape, np.nan)
    for i, seed in enumerate(seeds):
        for fold in sorted(set(data['folds'].tolist())):
            held = data['folds'] == fold
            head = load_head(Path(root) / f'{arm}-seed{seed}-fold{fold}.pt', data['features'].shape[-1])
            output[i, held] = predict(head, data['features'][held], data['masks'][held])
    return output


def fold_estimates(data, thorough, habit, fold):
    """Everything fitted on the outer-training expert studies of one fold."""
    estimate = (data['folds'] != fold) & data['expert']; held = (data['folds'] == fold) & data['expert']
    states, gold = data['states'], data['gold']
    reliability = PooledReliability().fit(states[estimate], gold[estimate], [i for i, e in zip(data['ids'], estimate) if e],
                                          [i for i, h in zip(data['ids'], held) if h]).mean_
    emissions = class_emissions(states[estimate], gold[estimate])
    style = StyleEmissions().fit(states[estimate], gold[estimate], thorough[estimate], habit[estimate])
    slope, offset = compression(reliability, emissions); binary_slope, binary_offset = compression(BINARY_TARGET, emissions)
    return dict(reliability=reliability, emissions=emissions, prevalence=prevalence(gold[estimate]), style=style,
                like_class=class_likelihoods(emissions, states), like_style=style.likelihoods(states, thorough, habit),
                pooled_line=(slope, offset), binary_line=(binary_slope, binary_offset), expert_studies=int(estimate.sum()))


def train_new_arms(data, estimates, seeds, epochs, device, output, log=print):
    """Out-of-fold predictions of the two forward arms for every study; one saved head per seed and fold."""
    from .external_validation import load_head
    predictions = {arm: np.full((len(seeds),) + data['gold'].shape, np.nan) for arm in NEW_ARMS}
    for i, seed in enumerate(seeds):
        for fold, fitted in estimates.items():
            train = (data['folds'] != fold) & ~data['expert']; held = data['folds'] == fold
            for arm, like in (('forward', fitted['like_class']), ('forward_style', fitted['like_style'])):
                path = output / f'{arm}-seed{seed}-fold{fold}.pt'
                if path.exists() and path.with_suffix('.json').exists():
                    model = load_head(path, data['features'].shape[-1])
                else:
                    model, history = fit_forward(data['features'][train], data['masks'][train], like[train], epochs=epochs, seed=seed, device=device)
                    torch.save(model.state_dict(), path)
                    path.with_suffix('.json').write_text(json.dumps(dict(history=history, training_studies=int(train.sum()), device=str(device))))
                    model = model.cpu()
                predictions[arm][i, held] = predict(model, data['features'][held], data['masks'][held])
            log(json.dumps(dict(stage='forward_training', seed=seed, fold=int(fold))))
    return predictions


def registered_metrics(gold, groups, per_seed, references, iterations):
    """Registered metrics plus the calibration line for one arm; paired bootstrap against each reference arm."""
    ensemble = np.mean(per_seed, 0); cells = np.isfinite(gold)
    def line(p):
        return calibration_line(gold[cells], p[cells])
    entry = dict(per_seed=[dict(summary(evaluate(gold, p, False)), calibration=line(p)) for p in per_seed],
                 seed_ensemble=dict(summary(evaluate(gold, ensemble, False)), calibration=line(ensemble)))
    if iterations:
        entry['seed_ensemble']['calibration_slope_interval'] = group_interval(
            lambda index: calibration_line(gold[index], ensemble[index])['slope'], groups, iterations)
        for name, reference in references.items():
            entry[f'arm_minus_{name}'] = compare(gold, groups, reference, ensemble, iterations)
    return entry


def score_quality(gold, groups, score, reference, iterations):
    clipped = np.clip(score, 1e-3, 1 - 1e-3); cells = np.isfinite(gold)
    metrics = evaluate(gold, clipped, False)
    entry = dict(macro_auc=metrics['macro_auc'], brier=metrics['brier'],
                 log_loss=float(-np.mean(gold[cells] * np.log(clipped[cells]) + (1 - gold[cells]) * np.log(1 - clipped[cells]))),
                 ece=expected_calibration_error(gold[cells], clipped[cells]))
    if iterations and reference is not None:
        entry['score_minus_registered_target'] = compare(gold, groups, np.clip(reference, 1e-3, 1 - 1e-3), clipped, iterations)
    return entry


def beyond_report(gold, groups, states, scores, iterations):
    """Within-(finding, state) concordance of each score with expert truth, overall and for two report states."""
    strata = np.arange(12)[None, :] * 4 + states; output = {}
    for name, score in scores.items():
        entry = {}
        for label, keep in (('all_states', np.ones_like(states, bool)), ('unmentioned', states == UNMENTIONED), ('present', states == PRESENT)):
            def statistic(index):
                return stratified_concordance(gold[index][keep[index]], score[index][keep[index]], strata[index][keep[index]])['concordance']
            entry[label] = stratified_concordance(gold[keep], score[keep], strata[keep])
            if iterations:
                entry[label]['interval'] = group_interval(statistic, groups, iterations)
        output[name] = entry
    return output


def detection(gold, states, scores, state, positive):
    """Top-k check among expert cells in one report state; `positive` is the expert label being looked for."""
    cells = states == state; truth = (gold[cells] == positive).astype(float)
    return dict(cells=int(cells.sum()), positives=int(truth.sum()), base_rate=float(truth.mean()) if cells.any() else None,
                top_hits={name: expected_top_hits(truth, score[cells] if positive else 1 - score[cells]) for name, score in scores.items()})


def omission_atlas(states, fused, languages, expert, gold, groups, iterations, seed=2026):
    """Per language and finding: how often the finding is unmentioned, and the model-based omission rate."""
    unmentioned = states == UNMENTIONED; rng = np.random.default_rng(seed); rows = []
    def rate(index, finding):
        weight = fused[index, finding].sum()
        return float((fused[index, finding] * unmentioned[index, finding]).sum() / weight) if weight > 0 else None
    for language in ['all', *sorted(set(languages.tolist()))]:
        index = np.arange(len(states)) if language == 'all' else np.flatnonzero(languages == language)
        draws = [rng.choice(index, len(index)) for _ in range(iterations)]
        for f, finding in enumerate(FINDINGS):
            samples = [v for v in (rate(d, f) for d in draws) if v is not None]
            rows.append(dict(language=language, finding=finding, studies=len(index), unmentioned_share=float(unmentioned[index, f].mean()),
                             model_prevalence=float(fused[index, f].mean()), model_omission_rate=rate(index, f),
                             model_omission_interval=np.quantile(samples, [.025, .975]).tolist() if samples else None))
    check = []
    for f, finding in enumerate(FINDINGS):
        positive = expert & (gold[:, f] == 1); omitted = positive & unmentioned[:, f]
        def statistic(index, f=f):
            p = positive[index]
            return float((p & unmentioned[index, f]).sum() / p.sum()) if p.any() else None
        check.append(dict(finding=finding, expert_positives=int(positive.sum()), expert_omission_rate=float(omitted.sum() / positive.sum()) if positive.any() else None,
                          expert_interval=group_interval(lambda i: statistic(np.flatnonzero(expert)[i]), groups, iterations) if iterations else None,
                          model_rate_all_studies=rate(np.arange(len(states)), f), model_rate_expert_studies=rate(np.flatnonzero(expert), f)))
    return dict(rows=rows, expert_check=check,
                note='Model-based rates sum the fused posterior; their intervals resample studies and do not include model error')


def site_shortcut(features, masks, sites, minimum=40, seed=2026):
    """How well a linear probe reads the site group from the frozen image features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    sites = np.asarray(sites); names, counts = np.unique(sites, return_counts=True)
    keep = np.isin(sites, names[(counts >= minimum) & (names != 'unknown')])
    if len(set(sites[keep].tolist())) < 2:
        return dict(studies=int(keep.sum()), sites=int(len(set(sites[keep].tolist()))), accuracy=None, majority_share=None,
                    note='Fewer than two site groups with enough studies')
    pooled = (features * masks[..., None]).sum(1) / masks.sum(1, keepdims=True)
    predicted = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=300)), pooled[keep], sites[keep],
                                  cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    return dict(studies=int(keep.sum()), sites=int(len(set(sites[keep].tolist()))), accuracy=float((predicted == sites[keep]).mean()),
                majority_share=float(np.unique(sites[keep], return_counts=True)[1].max() / keep.sum()),
                note='Stratified 5-fold over studies; sites with fewer studies and the unknown-scanner group are left out')


def rank_agreement(first, second):
    """Per-finding Spearman correlation between seeds of two arms, never pairing a seed with itself."""
    seeds = len(first)
    if seeds < 2:
        return None
    return [float(np.mean([spearmanr(first[a][:, f], second[b][:, f]).statistic for a in range(seeds) for b in range(seeds) if a != b]))
            for f in range(12)]


def theory_check(data, estimates, registered, decompressed, groups, iterations):
    """T1: do binary and pooled rank studies alike?  T2: is the pooled arm compressed as predicted?"""
    gold = data['gold'][data['expert']]; expert = data['expert']
    cross = rank_agreement(registered['binary'], registered['pooled'])
    within = None if cross is None else np.mean([rank_agreement(registered[arm], registered[arm]) for arm in ('binary', 'pooled')], 0)
    slope = np.mean([e['pooled_line'][0] for e in estimates.values()], 0); offset = np.mean([e['pooled_line'][1] for e in estimates.values()], 0)
    pooled = registered['pooled'].mean(0)[expert]; standardised = decompressed['pooled_unclipped'].mean(0)[expert]
    def ols(y, x):
        x = x - x.mean(); return float((x * (y - y.mean())).sum() / (x ** 2).sum()) if (x ** 2).sum() > 0 else None
    def within_finding_slope(score, index=slice(None)):
        y, x = gold[index], score[index]; x = x - x.mean(0); y = y - y.mean(0)
        return float((x * y).sum() / (x ** 2).sum()) if (x ** 2).sum() > 0 else None
    findings = [dict(finding=name, slope_A=float(slope[f]), offset_B=float(offset[f]), predicted_label_on_prediction_slope=float(1 / slope[f]),
                     measured_label_on_prediction_slope=ols(gold[:, f], pooled[:, f]),
                     binary_pooled_rank_correlation=None if cross is None else cross[f],
                     same_arm_rank_correlation=None if cross is None else float(within[f])) for f, name in enumerate(FINDINGS)]
    measured = [r['measured_label_on_prediction_slope'] for r in findings]; predicted = [r['predicted_label_on_prediction_slope'] for r in findings]
    return dict(findings=findings,
                rank_agreement=dict(binary_versus_pooled_mean=None if cross is None else float(np.mean(cross)),
                                    same_arm_mean=None if cross is None else float(np.mean(within)),
                                    note='Spearman correlation of out-of-fold predictions over all studies, between different seeds only'),
                compression=dict(
                    label_on_pooled_prediction_slope=within_finding_slope(pooled),
                    label_on_pooled_prediction_interval=group_interval(lambda i: within_finding_slope(pooled, i), groups, iterations) if iterations else None,
                    label_on_standardised_prediction_slope=within_finding_slope(standardised),
                    label_on_standardised_prediction_interval=group_interval(lambda i: within_finding_slope(standardised, i), groups, iterations) if iterations else None,
                    predicted_versus_measured_rank_correlation=float(spearmanr(predicted, measured).statistic),
                    note='Slopes are least squares of expert label on prediction with one intercept per finding. Theory: above 1 for the pooled arm, 1 after the line is divided out'))


def run_latent_truth(source_root, output_root, device='cpu', seeds=None, epochs=None, iterations=1000, log=print):
    source_root, output_root = Path(source_root), Path(output_root); output_root.mkdir(parents=True, exist_ok=True)
    data = load_comparison(source_root); manifest = data['manifest']; records = manifest['folds']
    seeds = list(seeds or manifest['seeds']); epochs = epochs or manifest['epochs']; started = time.time()
    with np.load(source_root / 'training-inputs.npz', allow_pickle=False) as saved:
        llm = saved['llm_probabilities'] if 'llm_probabilities' in saved.files else np.full(data['gold'].shape, np.nan)
    sites = np.asarray([r.get('site_group') or 'unknown' for r in records]); languages = np.asarray([r.get('language') or 'unknown' for r in records])
    states, expert = data['states'].astype(int), data['expert']; gold = data['gold'][expert]; groups = np.asarray(data['groups'])
    thorough, habit = thoroughness(states), site_habit(states, sites)
    folds = sorted(set(data['folds'].tolist()))
    estimates = {fold: fold_estimates(data, thorough, habit, fold) for fold in folds}

    registered = {arm: stored_out_of_fold(source_root, arm, seeds, data) for arm in ('binary', 'pooled')}
    control = {arm: float(max(np.abs(registered[arm][i][expert] - data['stored'][seed][arm]).max() for i, seed in enumerate(seeds))) for arm in registered}
    new = train_new_arms(data, estimates, seeds, epochs, device, output_root, log)

    # Fold-specific quantities laid out per study: each study is scored by estimates that excluded its fold.
    def per_study(build):
        first = build(estimates[folds[0]]); output = np.zeros_like(first)
        for fold in folds:
            held = data['folds'] == fold; output[held] = build(estimates[fold])[held]
        return output
    target = per_study(lambda e: e['reliability'][np.arange(12)[None, :], states])
    like_class, like_style = per_study(lambda e: e['like_class']), per_study(lambda e: e['like_style'])
    prior = per_study(lambda e: np.tile(e['prevalence'], (len(states), 1)))
    lines = {name: [per_study(lambda e, k=k, name=name: np.tile(e[name][k], (len(states), 1))) for k in (0, 1)] for name in ('pooled_line', 'binary_line')}
    decompressed = dict(pooled=decompress(registered['pooled'], *lines['pooled_line']), binary=decompress(registered['binary'], *lines['binary_line']),
                        pooled_unclipped=(registered['pooled'] - lines['pooled_line'][1]) / lines['pooled_line'][0])

    image = dict(binary=registered['binary'], pooled=registered['pooled'], forward=new['forward'], forward_style=new['forward_style'],
                 pooled_decompressed=decompressed['pooled'], binary_decompressed=decompressed['binary'])
    ensemble = {arm: values.mean(0) for arm, values in image.items()}
    trust = dict(class_conditional=posterior(prior, like_class), style=posterior(prior, like_style))
    fused = dict(class_conditional=posterior(ensemble['forward'], like_class), style=posterior(ensemble['forward_style'], like_style))
    binary_label = (states == PRESENT).astype(float); llm_or_target = np.where(np.isfinite(llm), llm, target)

    references = {arm: ensemble[arm][expert] for arm in ('pooled', 'binary')}
    result = dict(
        source_experiment=source_root.name, amendment='kneews-amendment-009', seeds=seeds, epochs=epochs, device=str(device),
        expert_studies=int(expert.sum()), independent_groups=int(len(set(groups.tolist()))), studies=int(len(states)),
        bootstrap_iterations=iterations, module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        control=dict(description='Saved binary and pooled heads re-scored here against their stored expert predictions', max_abs_prediction_difference=control),
        arms={arm: registered_metrics(gold, groups, [p[expert] for p in values], {k: v for k, v in references.items() if k != arm}, iterations)
              for arm, values in image.items()})
    log(json.dumps(dict(stage='registered_metrics', **{arm: round(entry['seed_ensemble']['brier'], 4) for arm, entry in result['arms'].items()})))
    result['theory'] = theory_check(data, estimates, registered, decompressed, groups, iterations)
    scores = dict(image_binary=ensemble['binary'], image_pooled=ensemble['pooled'], image_forward=ensemble['forward'],
                  image_forward_style=ensemble['forward_style'], trust_style=trust['style'], language_model_probability=llm,
                  fused_class_conditional=fused['class_conditional'], fused_style=fused['style'])
    result['beyond_report'] = beyond_report(gold, groups, states[expert], {name: s[expert] for name, s in scores.items()}, iterations)
    quality = dict(binary_report_label=binary_label, registered_target=target, language_model_or_registered=llm_or_target,
                   trust_class_conditional=trust['class_conditional'], trust_style=trust['style'], image_forward=ensemble['forward'],
                   image_forward_style=ensemble['forward_style'], fused_class_conditional=fused['class_conditional'], fused_style=fused['style'])
    result['target_quality'] = {name: score_quality(gold, groups, s[expert], None if name == 'registered_target' else target[expert], iterations)
                                for name, s in quality.items()}
    ranking = dict(registered_target=target[expert], image_forward_style=ensemble['forward_style'][expert],
                   fused_class_conditional=fused['class_conditional'][expert], fused_style=fused['style'][expert])
    result['detection'] = dict(omitted=detection(gold, states[expert], ranking, UNMENTIONED, 1),
                               unconfirmed=detection(gold, states[expert], ranking, PRESENT, 0),
                               note='Expected hits when tied scores are ordered at random. Cells are pooled over findings, so part of any gain is knowing which findings are omitted often; the within-stratum concordance removes that part')
    result['omission_atlas'] = omission_atlas(states, fused['style'], languages, expert, data['gold'], groups, iterations)
    result['estimates'] = dict(
        emissions=np.mean([e['emissions'] for e in estimates.values()], 0).tolist(), prevalence=np.mean([e['prevalence'] for e in estimates.values()], 0).tolist(),
        style_coefficients=[dict(fold=int(fold), **e['style'].coefficients()) for fold, e in estimates.items()],
        note='Means over the five outer folds; each fold uses its outer-training expert studies only')
    result['site_shortcut'] = site_shortcut(data['features'], data['masks'], sites)
    large_sites = [s for s in np.unique(sites) if (sites == s).sum() >= 40]
    result['reporting_habit'] = [dict(finding=name, mention_share=float((states[:, f] != UNMENTIONED).mean()), sites=len(large_sites),
                                      site_range=[float(v) for v in np.quantile([(states[sites == s, f] != UNMENTIONED).mean() for s in large_sites],
                                                                                  [0, .5, 1])] if large_sites else None)
                                 for f, name in enumerate(FINDINGS)]
    result['elapsed_seconds'] = time.time() - started
    np.savez_compressed(output_root / 'cells.npz', study_ids=np.asarray(data['ids']), states=states, folds=data['folds'], expert=expert,
                        languages=languages, sites=sites, registered_target=target, trust_style=trust['style'], trust_class_conditional=trust['class_conditional'],
                        image_forward=ensemble['forward'], image_forward_style=ensemble['forward_style'], image_pooled=ensemble['pooled'], image_binary=ensemble['binary'],
                        fused_style=fused['style'], fused_class_conditional=fused['class_conditional'], thoroughness=thorough, habit=habit)
    (output_root / 'results.json').write_text(json.dumps(result, indent=1, allow_nan=False))
    return result


def external_check(external_root, artifact_root, experiment_id, iterations=2000):
    """Zero-shot ACL check of the forward arms on KneeMRI, next to the registered arms (E8)."""
    from .external_validation import (ACL, checkpoint_sets, ensemble_probabilities, evaluate_outcomes, internal_acl_predictions,
                                      read_metadata, single_slot_inputs)
    from .transfer import operating_points
    artifact_root = Path(artifact_root); output = artifact_root / 'trust_v2' / experiment_id
    rows = read_metadata(Path(external_root) / 'download' / 'metadata.csv')
    with np.load(artifact_root / 'external' / 'kneemri' / 'features-primary.npz', allow_pickle=False) as saved:
        if saved['ids'].tolist() != [r['volumeFilename'] for r in rows]:
            raise ValueError('Saved external embeddings do not match the metadata; run external-kneemri first')
        features = saved['features']; signature = str(saved['signature'])
    sets, _, manifest = checkpoint_sets(artifact_root, experiment_id)
    if signature != manifest['feature_signature']:
        raise ValueError('External embeddings were produced by a different encoder configuration')
    folds = sorted({r['fold'] for r in manifest['folds'] if r['is_gold']})
    chosen = {arm: sets[arm] for arm in ('pooled', 'binary')}
    for arm in NEW_ARMS:
        chosen[arm] = {seed: {fold: output / f'{arm}-seed{seed}-fold{fold}.pt' for fold in folds} for seed in manifest['seeds']}
    missing = [str(p) for heads in chosen.values() for fold_heads in heads.values() for p in fold_heads.values() if not p.exists()]
    if missing:
        raise ValueError(f'Missing saved heads; run latent-truth first: {missing[:2]}')
    diagnosis = np.asarray([int(r['aclDiagnosis']) for r in rows]); clusters = np.asarray([r['examId'] for r in rows])
    x, mask = single_slot_inputs(features)
    probabilities = {arm: ensemble_probabilities(heads, x, mask)[:, ACL] for arm, heads in chosen.items()}
    internal_y, _, internal = internal_acl_predictions(artifact_root / 'experiments' / experiment_id, chosen)
    points = operating_points((diagnosis > 0).astype(float), clusters, probabilities, internal_y,
                              {arm: internal[(arm, 'single_sequence')] for arm in chosen}, min(iterations, 1000))
    result = dict(source_experiment=experiment_id, dataset='KneeMRI', finding='ACL', volumes=len(rows), exams=int(len(set(clusters.tolist()))),
                  outcomes=evaluate_outcomes(diagnosis, probabilities, clusters, 'pooled', iterations),
                  operating_points={arm: {k: v for k, v in entry.items() if k in ('at_half', 'internal_threshold', 'ranking')} for arm, entry in points.items()},
                  bootstrap=dict(iterations=iterations, unit='exam', seed=2026, reference_arm='pooled'),
                  note='Same saved external embeddings and the same fold-and-seed ensemble rule as the earlier external validation; only the heads differ')
    (output / 'external.json').write_text(json.dumps(result, indent=1, allow_nan=False))
    return result


def fit_calibration(truth, probability, ridge=RIDGE):
    """Logistic map with one slope, one intercept and shrunken per-finding offsets, fitted on expert cells."""
    truth = np.asarray(truth, float); z = logit(np.clip(np.asarray(probability, float), 1e-6, 1 - 1e-6))
    design = np.zeros((truth.size, 14)); design[:, 0] = 1; design[:, 1] = z.ravel()
    design[np.arange(truth.size), 2 + np.tile(np.arange(12), len(truth))] = 1
    return ridge_logistic(design, truth.ravel(), np.r_[np.full(2, 1e-8), np.full(12, ridge)])


def apply_calibration(theta, probability):
    z = logit(np.clip(np.asarray(probability, float), 1e-6, 1 - 1e-6))
    return expit(theta[0] + theta[1] * z + theta[2:][None, :])


def recalibration_study(source_root, output_root, seeds=None, iterations=1000, log=print):
    """Addendum 1: every arm recalibrated on the outer-training expert studies, then compared on the held-out ones."""
    from .external_validation import load_head
    source_root, output_root = Path(source_root), Path(output_root)
    data = load_comparison(source_root); seeds = list(seeds or data['manifest']['seeds'])
    expert = data['expert']; gold = data['gold'][expert]; groups = np.asarray(data['groups']); folds = sorted(set(data['folds'].tolist()))
    roots = dict(binary=source_root, pooled=source_root, forward=output_root, forward_style=output_root)
    raw = {arm: np.full((len(seeds),) + data['gold'].shape, np.nan) for arm in roots}; recalibrated = {arm: np.full_like(raw[arm], np.nan) for arm in roots}
    slopes = {arm: [] for arm in roots}
    for arm, root in roots.items():
        for i, seed in enumerate(seeds):
            for fold in folds:
                head = load_head(root / f'{arm}-seed{seed}-fold{fold}.pt', data['features'].shape[-1])
                estimate = (data['folds'] != fold) & expert; held = (data['folds'] == fold) & expert
                theta = fit_calibration(data['gold'][estimate], predict(head, data['features'][estimate], data['masks'][estimate]))
                raw[arm][i, held] = predict(head, data['features'][held], data['masks'][held])
                recalibrated[arm][i, held] = apply_calibration(theta, raw[arm][i, held]); slopes[arm].append(float(theta[1]))
        log(json.dumps(dict(stage='recalibration', arm=arm, mean_fitted_slope=round(float(np.mean(slopes[arm])), 3))))
    reference = recalibrated['pooled'].mean(0)[expert]
    arms = {}
    for arm in roots:
        entry = registered_metrics(gold, groups, [p[expert] for p in recalibrated[arm]], {} if arm == 'pooled' else dict(recalibrated_pooled=reference), iterations)
        entry['fitted_slope'] = dict(mean=float(np.mean(slopes[arm])), low=float(np.min(slopes[arm])), high=float(np.max(slopes[arm])), fits=len(slopes[arm]))
        entry['before'] = dict(summary(evaluate(gold, raw[arm].mean(0)[expert], False)))
        arms[arm] = entry
    result = dict(source_experiment=source_root.name, amendment='kneews-amendment-009 addendum 1', seeds=seeds, expert_studies=int(expert.sum()),
                  bootstrap_iterations=iterations, arms=arms,
                  note='Decided after the first results were seen. The map is fitted on outer-training expert studies, which share site groups with '
                       'the training studies; the held-out studies do not. A fitted slope below 1 means the head was over-confident.')
    (output_root / 'recalibration.json').write_text(json.dumps(result, indent=1, allow_nan=False))
    return result


def followup_study(source_root, output_root, seeds=None, iterations=1000, log=print):
    """Addendum 2: E3 with fold-separated groups, and the fused trust value rebuilt on recalibrated image probabilities."""
    from .external_validation import load_head
    source_root, output_root = Path(source_root), Path(output_root)
    data = load_comparison(source_root); manifest = data['manifest']; seeds = list(seeds or manifest['seeds'])
    with np.load(output_root / 'cells.npz', allow_pickle=False) as saved:
        cells = {name: saved[name] for name in saved.files}
    if cells['study_ids'].tolist() != list(data['ids']):
        raise ValueError('Saved scores do not match the experiment; run latent-truth first')
    with np.load(source_root / 'training-inputs.npz', allow_pickle=False) as saved:
        llm = saved['llm_probabilities'] if 'llm_probabilities' in saved.files else np.full(data['gold'].shape, np.nan)
    states, expert, fold_of = data['states'].astype(int), data['expert'], data['folds']
    gold = data['gold'][expert]; groups = np.asarray(data['groups']); held_states = states[expert]; folds = sorted(set(fold_of.tolist()))
    sites = np.asarray([r.get('site_group') or 'unknown' for r in manifest['folds']])
    thorough, habit = thoroughness(states), site_habit(states, sites)

    recalibrated = np.full((len(seeds),) + data['gold'].shape, np.nan); like = np.zeros(data['gold'].shape + (2,))
    for fold in folds:
        estimate = (fold_of != fold) & expert; held = (fold_of == fold) & expert
        like[held] = fold_estimates(data, thorough, habit, fold)['like_style'][held]
        for i, seed in enumerate(seeds):
            head = load_head(output_root / f'forward_style-seed{seed}-fold{fold}.pt', data['features'].shape[-1])
            theta = fit_calibration(data['gold'][estimate], predict(head, data['features'][estimate], data['masks'][estimate]))
            recalibrated[i, held] = apply_calibration(theta, predict(head, data['features'][held], data['masks'][held]))
    image = recalibrated.mean(0)[expert]; fused = posterior(image, like[expert])

    scores = {name: cells[name][expert] for name in ('image_binary', 'image_pooled', 'image_forward', 'image_forward_style', 'trust_style',
                                                     'trust_class_conditional', 'registered_target', 'fused_class_conditional', 'fused_style')}
    scores.update(language_model_probability=llm[expert], image_forward_style_recalibrated=image, fused_style_recalibrated=fused)
    strata = (np.arange(12)[None, :] * 4 + held_states) * 100 + fold_of[expert][:, None]; within = {}
    for name, score in scores.items():
        entry = {}
        for label, keep in (('all_states', np.ones_like(held_states, bool)), ('unmentioned', held_states == UNMENTIONED), ('present', held_states == PRESENT)):
            def statistic(index):
                return stratified_concordance(gold[index][keep[index]], score[index][keep[index]], strata[index][keep[index]])['concordance']
            entry[label] = stratified_concordance(gold[keep], score[keep], strata[keep])
            if iterations:
                entry[label]['interval'] = group_interval(statistic, groups, iterations)
        within[name] = entry
        log(json.dumps(dict(stage='within_fold_concordance', score=name, unmentioned=entry['unmentioned']['concordance'])))
    target = cells['registered_target'][expert]
    quality = {name: score_quality(gold, groups, score, None if name == 'registered_target' else target, iterations)
               for name, score in (('registered_target', target), ('fused_style', cells['fused_style'][expert]), ('fused_style_recalibrated', fused),
                                   ('image_forward_style_recalibrated', image))}
    ranking = dict(registered_target=target, fused_style=cells['fused_style'][expert], fused_style_recalibrated=fused)
    result = dict(source_experiment=source_root.name, amendment='kneews-amendment-009 addendum 2', seeds=seeds, expert_studies=int(expert.sum()),
                  bootstrap_iterations=iterations, beyond_report_within_fold=within, target_quality=quality,
                  detection=dict(omitted=detection(gold, held_states, ranking, UNMENTIONED, 1), unconfirmed=detection(gold, held_states, ranking, PRESENT, 0)),
                  note='Groups are finding, report state and fold, so a value that is constant per report state inside a fold scores exactly 0.5. '
                       'Pairs are formed inside one fold only, which leaves fewer pairs than the declared analysis.')
    (output_root / 'followup.json').write_text(json.dumps(result, indent=1, allow_nan=False))
    return result


def worklist_check(source_root, output_root):
    """E5 broken down by finding: how many expert cells stand behind each finding's flags, and how they were ranked."""
    source_root, output_root = Path(source_root), Path(output_root); data = load_comparison(source_root)
    with np.load(output_root / 'cells.npz', allow_pickle=False) as saved:
        cells = {name: saved[name] for name in ('study_ids', 'states', 'folds', 'expert', 'fused_style')}
    if cells['study_ids'].tolist() != list(data['ids']):
        raise ValueError('Saved scores do not match the experiment; run latent-truth first')
    expert = cells['expert']; gold = data['gold'][expert]; states = cells['states'][expert]; folds = cells['folds'][expert]; fused = cells['fused_style'][expert]
    output = {}
    for kind, state, positive in (('omitted', UNMENTIONED, 1), ('unconfirmed', PRESENT, 0)):
        rows = []
        for f, name in enumerate(FINDINGS):
            keep = states[:, f] == state; truth = (gold[keep, f] == positive).astype(float); score = fused[keep, f] if positive else 1 - fused[keep, f]
            ranked = stratified_concordance(truth, score, folds[keep])   # pairs inside one fold only, as in addendum 2
            rows.append(dict(finding=name, expert_cells=int(keep.sum()), true_cases=int(truth.sum()), concordance=ranked['concordance'], pairs=ranked['pairs'],
                             report_only_cells=int(((cells['states'][:, f] == state) & ~expert).sum())))
        output[kind] = rows
    output['note'] = ('Expert-read cells in the same report state, per finding. Concordance compares a true case with a non-case inside one fold; '
                      'with few pairs it is unstable, and with none the flags of that finding are unchecked.')
    (output_root / 'worklist_check.json').write_text(json.dumps(output, indent=1, allow_nan=False))
    return output
