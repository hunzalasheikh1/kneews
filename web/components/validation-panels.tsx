'use client';
import {useEffect,useState} from 'react';
import {FlaskConical,Globe,Layers,Microscope,ShieldCheck} from 'lucide-react';
import {getJSON} from '../lib/api';
import {HeatCell,LineChart} from './validation-charts';
import {TrustPanels,type Trust} from './trust-panels';

type Four={macro_auc:number;worst_finding_auc:number;brier:number;ece:number};
type Interval=number[]|null|undefined;
type BaselineRow={key:string;name:string;reference:string|null;seed_ensemble:Four;per_finding_auc?:Record<string,number|null>|null;per_seed_macro_auc:number[];pooled_minus_baseline:{brier:Interval;macro_auc:Interval}};
type ExternalArm={n:number;positives:number;auc:number;brier:number;ece:number;mean_probability:number;sensitivity_at_half:number|null;specificity_at_half:number|null;auc_interval?:number[];brier_interval?:number[];reference_minus_arm_interval?:number[];reference_minus_arm_brier_interval?:number[]};
type Validation={experiment_id:string;status:string;trust:Trust;
 baselines:{available:boolean;rows?:BaselineRow[];reference?:Record<string,Four>;reference_per_finding_auc?:Record<string,Record<string,number|null>|null>;protocol?:string;control_max_difference?:number;expert_studies?:number;seeds?:number[]};
 depth:{available:boolean;reference?:Record<string,Four>;pooling?:(Four&{pooling:number|string;registered:boolean})[];pooling_note?:string;
  efficiency?:{expert_studies_for_reliability:number;all_available:boolean;repeats:number;macro_auc:{mean:number;sd:number};brier:{mean:number;sd:number};ece:{mean:number;sd:number}}[];efficiency_note?:string;
  image_informed?:{seed_ensemble:Four;minus_pooled:{brier:Interval;macro_auc:Interval};minus_binary:{brier:Interval;macro_auc:Interval};note:string}};
 external:{available:boolean;dataset?:{name:string;doi:string;licence:string;volumes:number;exams:number;sequence:string;diagnosis_counts:Record<string,number>};input?:string;
  outcomes?:Record<string,Record<string,ExternalArm>>;sensitivity?:{variant:string;assumed_field_of_view_mm:number;reversed_slices:boolean;auc:Record<string,number>}[];
  internal_reference?:{expert_studies_with_sequence:number;arms:Record<string,Record<string,ExternalArm>>};in_domain_probe?:ExternalArm&{note:string};
  literature?:{source:string;setting:string;auc:number;interval:number[]|null;comparable:string}[];limits?:string[];excluded_arms?:Record<string,string>};
 transfer:{available:boolean;target?:number;exams?:number;volumes?:number;operating_points?:Record<string,Operating>;
  adaptation?:{note:string;repeats:number;rows:{labelled_exams:number;methods:Record<string,Record<string,Spread>>;calibrated_threshold:Record<string,Spread>;
   kneews_minus_scratch_auc:{mean:number;low:number;high:number;share_of_draws_kneews_higher:number};recalibration_negative_slope_draws:number}[]}};
 attribution:{available:boolean;expert_studies?:number;note?:string;arms?:Record<string,{full_macro_auc:number|null;full_per_finding_auc:Record<string,number|null>;slots:Slot[]}>;
  slice_evidence?:{all:Localisation;by_diagnosis:Record<string,Localisation>;mean_score_by_position:Record<string,number[]>;note:string}|null};
 encoders:{available:boolean;encoders?:Record<string,{name:string;pretraining:string;embedding_dimension:number}>;unavailable?:Record<string,string>;reference?:string;
  outcomes?:Record<string,Record<string,ExternalArm>>;limits?:string[]}};
type Spread={mean:number;low:number;high:number}|null;
type Point={threshold:number;sensitivity:number|null;specificity:number|null};
type Operating={at_half:Point;internal_threshold?:{chosen_on:Point;applied_externally:Point};roc:{false_positive_rate:number;true_positive_rate:number}[];
 ranking:{sensitivity_at_target_specificity:number;specificity_at_target_sensitivity:number;sensitivity_interval:number[]|null;specificity_interval:number[]|null}};
type Slot={slot:number;name:string;expert_studies_with_slot:number;mean_attention_when_present:number|null;only_macro_auc?:number|null;only_per_finding_auc?:Record<string,number|null>;
 full_same_studies_macro_auc?:number|null;hidden_macro_auc?:number|null;studies_changed?:number;full_minus_hidden?:{macro_auc:number[];brier:number[]}|null};
type Hit={hit_rate:number;chance_rate:number;hit_minus_chance_interval:number[]|null};
type Localisation={volumes:number;centre_slice:Hit;any_input_slice:Hit;distance_slices:{top_position:number;any_position:number;top_minus_any_interval:number[]|null}};
const FINDINGS=['ACL','MCL','Medial Meniscus','Lateral Meniscus','Medial OA','Lateral OA','PF OA','Effusion','Synovitis',"Baker's",'Contusion','Fracture'];
const pct=(n:number|null|undefined)=>n==null?'—':(n*100).toFixed(0)+'%';
const spread=(v:Spread,digits=3)=>v?`${v.mean.toFixed(digits)} (${v.low.toFixed(2)}–${v.high.toFixed(2)})`:'—';


const ARM_NAMES:Record<string,string>={binary:'Binary report targets',masked:'Masked targets',pooled:'Pooled reliability (proposed)',reserve:'Gold-free reserve',final_pooled:'Final all-study pooled model',bce_control:'Binary targets (control rerun)',label_smoothing:'Label smoothing',bootstrap_hard:'Hard bootstrapping',gce:'Generalized cross-entropy',sce:'Symmetric cross-entropy',coteaching:'Co-teaching',elr:'Early-learning regularization',asl:'Asymmetric loss'};
const OUTCOME_NAMES:Record<string,string>={any_injury_vs_healthy:'Any ACL injury vs healthy',complete_rupture_vs_healthy:'Complete rupture vs healthy',partial_injury_vs_healthy:'Partial injury vs healthy'};
const num=(n:number|null|undefined,digits=3)=>n==null?'—':n.toFixed(digits);
const range=(i:Interval,digits=3)=>i&&i.length===2?`${i[0].toFixed(digits)} to ${i[1].toFixed(digits)}`:'—';
// An interval that excludes zero is the only case described as a supported difference.
function verdict(i:Interval,lowerIsBetter:boolean){
 if(!i||i.length!==2)return {text:'—',tone:''};
 if(i[0]>0)return {text:lowerIsBetter?'Proposed worse':'Proposed better',tone:lowerIsBetter?'worse':'better'};
 if(i[1]<0)return {text:lowerIsBetter?'Proposed better':'Proposed worse',tone:lowerIsBetter?'better':'worse'};
 return {text:'No supported difference',tone:''};
}
function Verdict({interval,lowerIsBetter}:{interval:Interval;lowerIsBetter:boolean}){const v=verdict(interval,lowerIsBetter);return <span className={`verdict ${v.tone}`}>{v.text}</span>}
function Unavailable({title}:{title:string}){return <div className="empty"><FlaskConical size={30}/><h3>{title}</h3><p>This analysis has not been run on this machine yet.</p></div>}

function External({data}:{data:Validation['external']}){
 const [outcome,setOutcome]=useState('any_injury_vs_healthy');
 if(!data.available||!data.outcomes||!data.dataset)return <section className="panel"><Unavailable title="External validation not available"/></section>;
 const arms=data.outcomes[outcome],proposed=arms.pooled,rupture=data.outcomes.complete_rupture_vs_healthy.pooled,probe=data.in_domain_probe;
 const rows=Object.entries(arms).filter(([key])=>key!=='bce_control').sort((a,b)=>b[1].auc-a[1].auc);
 return <>
  <div className="stats validation-stats">
   <div className="stat"><div className="stat-top">External scans<Globe size={17}/></div><strong>{data.dataset.volumes}</strong><small>{data.dataset.exams} exams · a hospital never used in training</small></div>
   <div className="stat"><div className="stat-top">Any ACL injury · AUC<Microscope size={17}/></div><strong>{num(data.outcomes.any_injury_vs_healthy.pooled.auc)}</strong><small>95% interval {range(data.outcomes.any_injury_vs_healthy.pooled.auc_interval)}</small></div>
   <div className="stat"><div className="stat-top">Complete rupture · AUC<ShieldCheck size={17}/></div><strong>{num(rupture.auc)}</strong><small>95% interval {range(rupture.auc_interval)}</small></div>
   <div className="stat"><div className="stat-top">Same-hospital ceiling · AUC<Layers size={17}/></div><strong>{num(probe?.auc)}</strong><small>Supervised probe on the same image features</small></div>
  </div>
  <section className="panel">
   <div className="section-title"><div><h2>External validation · {data.dataset.name}</h2><p>{data.dataset.sequence}. Labels by radiologists; no model, label or setting was derived from this dataset.</p></div>
    <div className="segmented">{Object.keys(data.outcomes).map(key=><button key={key} className={key===outcome?'selected':''} onClick={()=>setOutcome(key)}>{OUTCOME_NAMES[key]}</button>)}</div></div>
   <div className="audit-strip"><span><strong>{proposed.n}</strong> scans in this comparison</span><span><strong>{proposed.positives}</strong> injured</span><span>Input: {data.input}</span></div>
   <div className="table-wrap"><table><thead><tr><th>METHOD</th><th>AUC</th><th>95% INTERVAL</th><th>PROPOSED − METHOD (AUC)</th><th>BRIER</th><th>PROPOSED − METHOD (BRIER)</th><th>SENS. / SPEC. AT 0.5</th></tr></thead>
    <tbody>{rows.map(([key,m])=><tr key={key} className={key==='pooled'?'proposed-row':''}><td><strong>{ARM_NAMES[key]||key}</strong></td><td>{num(m.auc)}</td><td>{range(m.auc_interval)}</td>
     <td>{key==='pooled'?'Reference':<>{range(m.reference_minus_arm_interval)} <Verdict interval={m.reference_minus_arm_interval} lowerIsBetter={false}/></>}</td><td>{num(m.brier)}</td>
     <td>{key==='pooled'?'Reference':<>{range(m.reference_minus_arm_brier_interval,4)} <Verdict interval={m.reference_minus_arm_brier_interval} lowerIsBetter/></>}</td>
     <td>{num(m.sensitivity_at_half,2)} / {num(m.specificity_at_half,2)}</td></tr>)}</tbody></table></div>
   <p className="panel-note">Intervals come from 2,000 bootstrap resamples of whole exams. A difference is called supported only when its interval excludes zero.</p>
  </section>
  <div className="validation-grid">
   <section className="panel"><div className="section-title"><div><h2>Where the gap comes from</h2><p>The same held-out models on the internal expert studies, ACL only.</p></div></div>
    <div className="table-wrap"><table><thead><tr><th>SETTING</th><th>SCANS</th><th>AUC</th><th>95% INTERVAL</th></tr></thead><tbody>
     <tr><td><strong>Internal, all sequences</strong></td><td>{data.internal_reference?.expert_studies_with_sequence}</td><td>{num(data.internal_reference?.arms.pooled.all_sequences.auc)}</td><td>{range(data.internal_reference?.arms.pooled.all_sequences.auc_interval)}</td></tr>
     <tr><td><strong>Internal, one sequence only</strong></td><td>{data.internal_reference?.expert_studies_with_sequence}</td><td>{num(data.internal_reference?.arms.pooled.single_sequence.auc)}</td><td>{range(data.internal_reference?.arms.pooled.single_sequence.auc_interval)}</td></tr>
     <tr><td><strong>External, one sequence</strong></td><td>{data.outcomes.any_injury_vs_healthy.pooled.n}</td><td>{num(data.outcomes.any_injury_vs_healthy.pooled.auc)}</td><td>{range(data.outcomes.any_injury_vs_healthy.pooled.auc_interval)}</td></tr>
     <tr><td><strong>External, supervised probe</strong></td><td>{probe?.n}</td><td>{num(probe?.auc)}</td><td>{range(probe?.auc_interval)}</td></tr>
    </tbody></table></div>
    <p className="panel-note">The first two rows show the effect of restricting the input to one sequence; the third adds the change of hospital and labels. The supervised probe was trained on the external labels and marks what these frozen image features reach there.</p></section>
   <section className="panel"><div className="section-title"><div><h2>Published results on this dataset</h2><p>Different test subsets; context, not a controlled comparison.</p></div></div>
    <div className="table-wrap"><table><thead><tr><th>SOURCE</th><th>SETTING</th><th>AUC</th></tr></thead><tbody>{data.literature?.map(row=><tr key={row.source+row.setting}><td><strong>{row.source}</strong></td><td>{row.setting}</td><td>{num(row.auc)}{row.interval?` (${range(row.interval)})`:''}</td></tr>)}</tbody></table></div>
    <div className="table-wrap"><table><thead><tr><th>ASSUMED FIELD OF VIEW</th><th>PROPOSED</th><th>BINARY</th><th>FINAL MODEL</th></tr></thead><tbody>{data.sensitivity?.map(row=><tr key={row.variant}><td><strong>{row.assumed_field_of_view_mm} mm{row.reversed_slices?' · reversed slice order':''}{row.variant==='primary'?' · primary':''}</strong></td><td>{num(row.auc.pooled)}</td><td>{num(row.auc.binary)}</td><td>{num(row.auc.final_pooled)}</td></tr>)}</tbody></table></div>
    <p className="panel-note">The dataset is distributed without voxel spacing, so the field of view is an assumption fixed in advance and varied here.</p></section>
  </div>
  <section className="panel"><div className="section-title"><div><h2>Limits of this validation</h2></div></div><ul className="limit-list">{data.limits?.map(item=><li key={item}>{item}</li>)}</ul></section>
 </>;
}

function Baselines({data}:{data:Validation['baselines']}){
 if(!data.available||!data.rows||!data.reference)return <section className="panel"><Unavailable title="Baseline comparison not available"/></section>;
 const reference=data.reference;
 return <section className="panel">
  <div className="section-title"><div><h2>Published noisy-label methods under the same protocol</h2><p>Same image features, folds, seeds and classifier head as the proposed method. Only the training loss changes.</p></div><span className="tag">{data.expert_studies} EXPERT STUDIES · {data.seeds?.length} SEEDS</span></div>
  <div className="table-wrap"><table><thead><tr><th>METHOD</th><th>SOURCE</th><th>MACRO AUC</th><th>WORST FINDING</th><th>BRIER</th><th>CALIBRATION ERROR</th><th>PROPOSED − METHOD (BRIER)</th><th>PROPOSED − METHOD (AUC)</th></tr></thead><tbody>
   <tr className="proposed-row"><td><strong>{ARM_NAMES.pooled}</strong></td><td>This project</td><td>{num(reference.pooled.macro_auc)}</td><td>{num(reference.pooled.worst_finding_auc)}</td><td>{num(reference.pooled.brier)}</td><td>{num(reference.pooled.ece)}</td><td>Reference</td><td>Reference</td></tr>
   {data.rows.map(row=><tr key={row.key}><td><strong>{row.name}</strong></td><td>{row.reference||'Registered baseline'}</td><td>{num(row.seed_ensemble.macro_auc)}</td><td>{num(row.seed_ensemble.worst_finding_auc)}</td><td>{num(row.seed_ensemble.brier)}</td><td>{num(row.seed_ensemble.ece)}</td>
    <td>{range(row.pooled_minus_baseline.brier)} <Verdict interval={row.pooled_minus_baseline.brier} lowerIsBetter/></td><td>{range(row.pooled_minus_baseline.macro_auc)} <Verdict interval={row.pooled_minus_baseline.macro_auc} lowerIsBetter={false}/></td></tr>)}
  </tbody></table></div>
  <p className="panel-note">Seed-ensemble scores on held-out expert studies; paired intervals resample connected scanner groups. Control check: the largest difference between the rerun binary arm and the stored one is {data.control_max_difference}. Baseline settings are the values published by each method&apos;s authors and were not tuned.</p>
 </section>;
}

function Depth({data}:{data:Validation['depth']}){
 if(!data.available||!data.pooling||!data.efficiency||!data.image_informed||!data.reference)return <section className="panel"><Unavailable title="Depth studies not available"/></section>;
 const informed=data.image_informed,pooled=data.reference.pooled;
 return <>
  <section className="panel"><div className="section-title"><div><h2>Image-informed reliability targets</h2><p>An extension of the proposed method: the training target depends on the report state and on gold-free image evidence, so two studies with the same report wording can receive different targets.</p></div><span className="tag">EXPLORATORY</span></div>
   <div className="table-wrap"><table><thead><tr><th>METHOD</th><th>MACRO AUC</th><th>WORST FINDING</th><th>BRIER</th><th>CALIBRATION ERROR</th></tr></thead><tbody>
    <tr className="proposed-row"><td><strong>Image-informed pooled reliability</strong></td><td>{num(informed.seed_ensemble.macro_auc)}</td><td>{num(informed.seed_ensemble.worst_finding_auc)}</td><td>{num(informed.seed_ensemble.brier)}</td><td>{num(informed.seed_ensemble.ece)}</td></tr>
    <tr><td><strong>{ARM_NAMES.pooled}</strong></td><td>{num(pooled.macro_auc)}</td><td>{num(pooled.worst_finding_auc)}</td><td>{num(pooled.brier)}</td><td>{num(pooled.ece)}</td></tr>
    <tr><td><strong>{ARM_NAMES.binary}</strong></td><td>{num(data.reference.binary.macro_auc)}</td><td>{num(data.reference.binary.worst_finding_auc)}</td><td>{num(data.reference.binary.brier)}</td><td>{num(data.reference.binary.ece)}</td></tr>
   </tbody></table></div>
   <div className="audit-strip"><span>Brier difference from pooled: <strong>{range(informed.minus_pooled.brier,4)}</strong></span><span>from binary: <strong>{range(informed.minus_binary.brier,4)}</strong></span><span>AUC difference from pooled: <strong>{range(informed.minus_pooled.macro_auc)}</strong></span></div>
   <p className="panel-note">Negative Brier differences favour the image-informed targets. This arm was added after the registered comparison and is reported as exploratory.</p></section>
  <div className="validation-grid">
   <section className="panel"><div className="section-title"><div><h2>How much sharing between findings</h2><p>From each finding estimated alone to one shared value per report state.</p></div></div>
    <div className="table-wrap"><table><thead><tr><th>POOLING STRENGTH</th><th>MACRO AUC</th><th>BRIER</th><th>CALIBRATION ERROR</th></tr></thead><tbody>{data.pooling.map(row=><tr key={String(row.pooling)} className={row.registered?'proposed-row':''}><td><strong>{row.pooling==='none'?'None':row.pooling==='complete'?'Complete':row.pooling}{row.registered?' · registered':''}</strong></td><td>{num(row.macro_auc)}</td><td>{num(row.brier)}</td><td>{num(row.ece)}</td></tr>)}</tbody></table></div>
    <p className="panel-note">{data.pooling_note}</p></section>
   <section className="panel"><div className="section-title"><div><h2>How many expert studies are needed</h2><p>Reliability estimated from fewer expert studies; evaluation unchanged.</p></div></div>
    <div className="table-wrap"><table><thead><tr><th>EXPERT STUDIES USED</th><th>MACRO AUC</th><th>BRIER</th><th>CALIBRATION ERROR</th></tr></thead><tbody>{data.efficiency.map(row=><tr key={row.expert_studies_for_reliability} className={row.all_available?'proposed-row':''}><td><strong>{row.expert_studies_for_reliability}{row.all_available?' · all available':''}</strong></td><td>{num(row.macro_auc.mean)} ± {num(row.macro_auc.sd)}</td><td>{num(row.brier.mean)} ± {num(row.brier.sd)}</td><td>{num(row.ece.mean)} ± {num(row.ece.sd)}</td></tr>)}</tbody></table></div>
    <p className="panel-note">Mean ± standard deviation over random subsets. {data.efficiency_note}.</p></section>
  </div>
 </>;
}

function Transfer({data}:{data:Validation['transfer']}){
 if(!data.available||!data.operating_points||!data.adaptation)return null;
 const points=data.operating_points,target=pct(data.target),rows=data.adaptation.rows;
 const roc=(['pooled','binary'] as const).filter(arm=>points[arm]).map(arm=>({key:arm,name:arm==='pooled'?'Proposed (pooled)':'Binary targets',points:points[arm].roc.map(p=>({x:p.false_positive_rate,y:p.true_positive_rate}))}));
 const curve=(method:string,name:string)=>({key:method,name,points:rows.map(r=>({x:r.labelled_exams,y:r.methods[method].auc?.mean??0}))});
 return <>
  <section className="panel"><div className="section-title"><div><h2>Operating points at the new hospital</h2><p>Any ACL injury against healthy. The ranking above is threshold-free; this shows what a threshold gives in practice.</p></div><span className="tag">EXPLORATORY</span></div>
   <div className="validation-grid inner">
    <LineChart title="ROC curves on the external dataset" series={roc} xLabel="False-positive rate" yLabel="Sensitivity" xTicks={[0,.2,.4,.6,.8,1]} yTicks={[0,.2,.4,.6,.8,1]} diagonal formatX={v=>v.toFixed(1)} formatY={v=>v.toFixed(2)} describeX={v=>`At ${(v*100).toFixed(0)}% false positives`}/>
    <div className="table-wrap"><table><thead><tr><th>THRESHOLD RULE</th><th>METHOD</th><th>SENSITIVITY</th><th>SPECIFICITY</th></tr></thead><tbody>
     {(['pooled','binary'] as const).filter(arm=>points[arm]).flatMap(arm=>{const p=points[arm],name=arm==='pooled'?'Proposed':'Binary';return [
      <tr key={arm+'half'} className={arm==='pooled'?'proposed-row':''}><td><strong>Fixed 0.5</strong></td><td>{name}</td><td>{pct(p.at_half.sensitivity)}</td><td>{pct(p.at_half.specificity)}</td></tr>,
      p.internal_threshold&&<tr key={arm+'internal'} className={arm==='pooled'?'proposed-row':''}><td><strong>Set on internal expert studies</strong> ({num(p.internal_threshold.applied_externally.threshold,2)})</td><td>{name}</td><td>{pct(p.internal_threshold.applied_externally.sensitivity)}</td><td>{pct(p.internal_threshold.applied_externally.specificity)}</td></tr>,
      <tr key={arm+'roc'} className={arm==='pooled'?'proposed-row':''}><td><strong>Best at {target} specificity</strong> (from the external curve)</td><td>{name}</td><td>{pct(p.ranking.sensitivity_at_target_specificity)} ({range(p.ranking.sensitivity_interval,2)})</td><td>{target}</td></tr>]})}
    </tbody></table></div>
   </div>
   <p className="panel-note">At 0.5 almost no injury is flagged, because external scores are low overall. The internal threshold of the proposed method does not carry over; the binary one does. Even with the best threshold, about one injury in three is caught at {target} specificity, so this output is a weak screen at this hospital. Dashed line: chance.</p></section>
  <section className="panel"><div className="section-title"><div><h2>Adapting with a few labelled external exams</h2><p>{data.adaptation.repeats} random draws per size from the {data.exams} external exams; each draw is scored on every exam outside it.</p></div><span className="tag">EXPLORATORY</span></div>
   <div className="validation-grid inner">
    <LineChart title="AUC against number of labelled external exams" series={[curve('zero_shot','Zero-shot, no labels'),curve('kneews_outputs','Proposed + labels'),curve('from_scratch','From scratch')]} xLabel="Labelled external exams (log scale)" yLabel="AUC" xTicks={rows.map(r=>r.labelled_exams)} yTicks={[.5,.55,.6,.65,.7,.75]} logX snap describeX={v=>`${v} labelled exams`} formatY={v=>v.toFixed(3)}/>
    <div className="table-wrap"><table><thead><tr><th>EXAMS</th><th>ZERO-SHOT</th><th>PROPOSED + LABELS</th><th>FROM SCRATCH</th><th>DRAWS PROPOSED HIGHER</th><th>THRESHOLD FROM THESE EXAMS: SENS. / SPEC.</th></tr></thead><tbody>
     {rows.map(r=><tr key={r.labelled_exams}><td><strong>{r.labelled_exams}</strong></td><td>{num(r.methods.zero_shot.auc?.mean)}</td><td>{spread(r.methods.kneews_outputs.auc)}</td><td>{spread(r.methods.from_scratch.auc)}</td><td>{pct(r.kneews_minus_scratch_auc.share_of_draws_kneews_higher)}</td><td>{pct(r.calibrated_threshold.sensitivity?.mean)} / {pct(r.calibrated_threshold.specificity?.mean)}</td></tr>)}
    </tbody></table></div>
   </div>
   <p className="panel-note">Zero-shot uses the proposed model unchanged. Proposed + labels fits a small model on its twelve outputs; from scratch fits the frozen image features directly. With few labels the weakly supervised model is the better starting point, and the unchanged model ranks best until about 320 labelled exams. Ten labelled exams are enough to set a threshold near {target} specificity. Brackets show the 2.5 to 97.5 percentile across draws, which is variation across label draws and not a population interval.</p></section>
 </>;
}

function PerFinding({data}:{data:Validation['baselines']}){
 const reference=data.reference_per_finding_auc;
 if(!data.rows||!reference?.pooled)return null;
 const rows=[{key:'pooled',name:ARM_NAMES.pooled,values:reference.pooled},...(reference.binary?[{key:'binary',name:ARM_NAMES.binary,values:reference.binary}]:[]),
  ...data.rows.filter(r=>r.key!=='bce_control'&&r.per_finding_auc).map(r=>({key:r.key,name:r.name,values:r.per_finding_auc!}))];
 const best=Object.fromEntries(FINDINGS.map(f=>[f,Math.max(...rows.map(r=>r.values?.[f]??0))]));
 return <section className="panel"><div className="section-title"><div><h2>Per-finding AUC</h2><p>Where each method is strong or weak. Darker is higher; the best value in each column is outlined.</p></div></div>
  <div className="table-wrap"><table className="heat-table"><thead><tr><th>METHOD</th>{FINDINGS.map(f=><th key={f}>{f.toUpperCase()}</th>)}</tr></thead><tbody>
   {rows.map(r=><tr key={r.key} className={r.key==='pooled'?'proposed-row':''}><td><strong>{r.name}</strong></td>{FINDINGS.map(f=><HeatCell key={f} value={r.values?.[f]} best={r.values?.[f]===best[f]}/>)}</tr>)}
  </tbody></table></div>
  <p className="panel-note">Seed-ensemble AUC on the held-out expert studies. With 58 studies a single finding rests on few positive cases, so column differences are indicative only.</p></section>;
}

function Encoders({data}:{data:Validation['encoders']}){
 if(!data.available||!data.encoders||!data.outcomes||!data.reference)return <section className="panel"><Unavailable title="Encoder benchmark not available"/></section>;
 const any=data.outcomes.any_injury_vs_healthy,rupture=data.outcomes.complete_rupture_vs_healthy,reference=data.reference;
 const better=Object.keys(data.encoders).filter(key=>key!==reference&&(any[key]?.reference_minus_arm_interval?.[1]??0)<0);
 const describe=(i:Interval)=>!i||i.length!==2?{text:'—',tone:''}:i[1]<0?{text:'Better than deployed',tone:'better'}:i[0]>0?{text:'Worse than deployed',tone:'worse'}:{text:'No supported difference',tone:''};
 return <section className="panel"><div className="section-title"><div><h2>Is the frozen image encoder the limit?</h2><p>The same supervised probe on the external dataset with the encoder swapped. Slice sampling, crop and pooling are unchanged.</p></div><span className="tag">EXPLORATORY</span></div>
  <div className="table-wrap"><table><thead><tr><th>ENCODER</th><th>PRETRAINING</th><th>FEATURE SIZE</th><th>ANY ACL INJURY · AUC</th><th>DEPLOYED − ENCODER (AUC)</th><th>COMPLETE RUPTURE · AUC</th></tr></thead><tbody>
   {Object.entries(data.encoders).map(([key,e])=>{const v=describe(any[key]?.reference_minus_arm_interval);return <tr key={key} className={key===reference?'proposed-row':''}><td><strong>{e.name}</strong></td><td>{e.pretraining}</td><td>{e.embedding_dimension}</td>
    <td>{num(any[key]?.auc)} ({range(any[key]?.auc_interval)})</td><td>{key===reference?'Reference':<>{range(any[key]?.reference_minus_arm_interval)} <span className={`verdict ${v.tone}`}>{v.text}</span></>}</td><td>{num(rupture[key]?.auc)} ({range(rupture[key]?.auc_interval)})</td></tr>})}
  </tbody></table></div>
  <p className="panel-note">{better.length?`Measurably better than the deployed encoder: ${better.map(key=>data.encoders![key].name).join(', ')}.`:'None of the larger or radiology-pretrained encoders is measurably better than the deployed one. Encoder size is therefore not what limits these features; the remaining suspects are that the encoder stays frozen and that each sequence is reduced to one average over slices.'}</p>
  {Object.keys(data.unavailable||{}).length>0&&<p className="panel-note">Not available on this machine: {Object.keys(data.unavailable!).join(', ')}.</p>}
  <ul className="limit-list">{data.limits?.map(item=><li key={item}>{item}</li>)}</ul></section>;
}

function Explanations({data}:{data:Validation['attribution']}){
 const [arm,setArm]=useState('pooled');
 if(!data.available||!data.arms)return <section className="panel"><Unavailable title="Explanation studies not available"/></section>;
 const current=data.arms[arm],slots=current.slots,evidence=data.slice_evidence;
 const names:Record<string,string>={healthy:'Healthy',partial_injury:'Partial injury',complete_rupture:'Complete rupture'};
 const matters=(i:number[]|undefined)=>!i?{text:'—',tone:''}:i[0]>0?{text:'Sequence matters',tone:'better'}:i[1]<0?{text:'Better without it',tone:'worse'}:{text:'No supported effect',tone:''};
 return <>
  <section className="panel"><div className="section-title"><div><h2>Which MRI sequences the model depends on</h2><p>Each sequence is shown alone, then hidden, on the {data.expert_studies} expert studies scored by models that never trained on them.</p></div>
   <div className="segmented">{Object.keys(data.arms).map(key=><button key={key} className={key===arm?'selected':''} onClick={()=>setArm(key)}>{ARM_NAMES[key]||key}</button>)}</div></div>
   <div className="audit-strip"><span>Macro AUC with every sequence: <strong>{num(current.full_macro_auc)}</strong></span><span>Attention is one weight per sequence, shared by all findings</span></div>
   <div className="table-wrap"><table><thead><tr><th>SEQUENCE</th><th>EXPERT STUDIES WITH IT</th><th>MEAN ATTENTION</th><th>AUC WITH ONLY THIS SEQUENCE</th><th>AUC WITH IT HIDDEN</th><th>ALL − HIDDEN (AUC)</th></tr></thead><tbody>
    {slots.map(slot=>{const v=matters(slot.full_minus_hidden?.macro_auc);return <tr key={slot.slot}><td><strong>{slot.name}</strong></td><td>{slot.expert_studies_with_slot}</td><td>{pct(slot.mean_attention_when_present)}</td><td>{num(slot.only_macro_auc)}</td><td>{num(slot.hidden_macro_auc)}</td>
     <td>{range(slot.full_minus_hidden?.macro_auc)} <span className={`verdict ${v.tone}`}>{v.text}</span></td></tr>})}
   </tbody></table></div>
   <p className="panel-note">The signal sits in the fluid-sensitive sequences. An effect is called supported only when its paired bootstrap interval excludes zero. Alone: only the expert studies that have the sequence. Hidden: all expert studies; a study is left unchanged when the sequence is absent or is its only one.</p></section>
  <section className="panel"><div className="section-title"><div><h2>AUC from one sequence alone, by finding</h2><p>Darker is higher. Last column: every sequence together.</p></div></div>
   <div className="table-wrap"><table className="heat-table"><thead><tr><th>FINDING</th>{slots.map(slot=><th key={slot.slot}>{slot.name.toUpperCase()}</th>)}<th>ALL SEQUENCES</th></tr></thead><tbody>
    {FINDINGS.map(f=><tr key={f}><td><strong>{f}</strong></td>{slots.map(slot=><HeatCell key={slot.slot} value={slot.only_per_finding_auc?.[f]}/>)}<HeatCell value={current.full_per_finding_auc[f]}/></tr>)}
   </tbody></table></div>
   <p className="panel-note">Sequences present in few expert studies (see the table above) give unstable values; a dash means a finding had only one class among those studies.</p></section>
  {evidence&&<section className="panel"><div className="section-title"><div><h2>Slice-level explanation: tested and rejected</h2><p>Does the slice the model scores highest for ACL fall inside the ACL region marked by radiologists in the external dataset?</p></div><span className="tag">NEGATIVE RESULT</span></div>
   <div className="audit-strip"><span>Top slice inside the marked region: <strong>{pct(evidence.all.centre_slice.hit_rate)}</strong></span><span>Expected by chance: <strong>{pct(evidence.all.centre_slice.chance_rate)}</strong></span><span>Difference interval: <strong>{range(evidence.all.centre_slice.hit_minus_chance_interval)}</strong></span><span>{evidence.all.volumes} volumes</span></div>
   <div className="validation-grid inner">
    <LineChart title="Mean single-slice ACL score by slice position and diagnosis" series={Object.entries(evidence.mean_score_by_position).map(([key,values])=>({key,name:names[key]||key,points:values.map((y,i)=>({x:i+1,y}))}))} xLabel="Sampled slice position (1 and 16 are the edges of the knee)" yLabel="Mean ACL score" xTicks={[1,4,7,10,13,16]} yTicks={[0,.1,.2,.3,.4]} snap={false} formatX={v=>v.toFixed(0)} describeX={v=>`Position ${v.toFixed(1)}`}/>
    <div className="table-wrap"><table><thead><tr><th>DIAGNOSIS</th><th>VOLUMES</th><th>TOP SLICE IN REGION</th><th>CHANCE</th><th>SLICES FROM REGION CENTRE: TOP / AVERAGE</th></tr></thead><tbody>
     {Object.entries(evidence.by_diagnosis).map(([key,row])=><tr key={key}><td><strong>{names[key]||key}</strong></td><td>{row.volumes}</td><td>{pct(row.centre_slice.hit_rate)}</td><td>{pct(row.centre_slice.chance_rate)}</td><td>{num(row.distance_slices.top_position,1)} / {num(row.distance_slices.any_position,1)}</td></tr>)}
    </tbody></table></div>
   </div>
   <p className="panel-note">The highest scores sit near the edges of the knee, not at the ligament, and less often in the marked region than chance. Injured knees score higher at every position, so the ACL output reflects knee-wide appearance, not the ligament slice. For this reason the Clinical screen shows sequence-level explanations only and no key slice. {evidence.note}</p></section>}
 </>;
}

export function ValidationPanels(){
 const [data,setData]=useState<Validation|null>(null),[error,setError]=useState(''),[view,setView]=useState('Label-trust model');
 useEffect(()=>{let active=true;getJSON<Validation>('/validation').then(d=>{if(active)setData(d)}).catch(e=>{if(active)setError((e as Error).message)});return()=>{active=false}},[]);
 if(error)return <div role="alert" className="alert error">{error}</div>;
 if(!data)return <section className="panel"><div className="empty"><p>Loading saved validation results…</p></div></section>;
 return <>
  <div className="validation-bar"><div className="segmented">{['Label-trust model','External validation','State-of-the-art comparison','Method depth','Explanations'].map(name=><button key={name} className={name===view?'selected':''} onClick={()=>setView(name)}>{name}</button>)}</div><span className="status">{data.status}</span></div>
  {view==='Label-trust model'&&<TrustPanels data={data.trust}/>}
  {view==='External validation'&&<><External data={data.external}/><Transfer data={data.transfer}/></>}
  {view==='State-of-the-art comparison'&&<><Baselines data={data.baselines}/><PerFinding data={data.baselines}/><Encoders data={data.encoders}/></>}
  {view==='Method depth'&&<Depth data={data.depth}/>}
  {view==='Explanations'&&<Explanations data={data.attribution}/>}
 </>;
}
