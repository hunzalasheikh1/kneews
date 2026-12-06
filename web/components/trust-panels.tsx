'use client';
import {useState} from 'react';
import {FlaskConical,Layers,Microscope,ScanSearch,ShieldCheck} from 'lucide-react';
import {HeatCell,LineChart} from './validation-charts';

type Interval=number[]|null|undefined;
type Pair={brier:Interval;macro_auc:Interval};
type Stat={mean:number;sd:number;replicates:number};
type Four={macro_auc:number;worst_finding_auc:number;brier:number;ece:number};
type Arm=Four&{key:string;calibration_slope:number;calibration_slope_interval?:Interval;per_seed_brier:number[];per_seed_macro_auc:number[];minus_pooled:Pair|null;minus_binary:Pair|null};
type Stratum={concordance:number|null;pairs:number;interval?:Interval};
type Detection={cells:number;positives:number;base_rate:number|null;top_hits:Record<string,Record<string,number>>};
type ExternalArm={n:number;positives:number;auc:number;brier:number;auc_interval?:number[];reference_minus_arm_interval?:number[]};
type SimMethod={macro_auc:Stat;brier:Stat;calibration_slope:Stat};
type Quality={macro_auc:number;brier:number;log_loss:number;minus_registered:Pair|null};
type SimCell={omission_shift:number;site_spread:number;expert_studies:number;replicates:number;omission_rate:number;mean_true_slope:number;interval_coverage:Stat;slope_error:Stat;methods:Record<string,SimMethod>};
export type Trust={available:boolean;expert_studies?:number;independent_groups?:number;studies?:number;seeds?:number[];
 control?:{max_abs_prediction_difference:Record<string,number>};arms?:Arm[];
 theory?:{findings:{finding:string;slope_A:number;offset_B:number;predicted_label_on_prediction_slope:number;measured_label_on_prediction_slope:number|null;binary_pooled_rank_correlation:number|null;same_arm_rank_correlation:number|null}[];
  rank_agreement:{binary_versus_pooled_mean:number|null;same_arm_mean:number|null};
  compression:{label_on_pooled_prediction_slope:number|null;label_on_pooled_prediction_interval:Interval;label_on_standardised_prediction_slope:number|null;label_on_standardised_prediction_interval:Interval}};
 beyond_report?:Record<string,Record<string,Stratum>>;
 target_quality?:Record<string,Quality>;
 detection?:{omitted:Detection;unconfirmed:Detection;note:string};
 atlas?:{rows:{language:string;finding:string;studies:number;unmentioned_share:number;model_prevalence:number;model_omission_rate:number|null;model_omission_interval:Interval}[];
  expert_check:{finding:string;expert_positives:number;expert_omission_rate:number|null;expert_interval:Interval;model_rate_all_studies:number|null;model_rate_expert_studies:number|null}[];note:string};
 estimates?:{style_coefficients:{fold:number;thoroughness_slope:{absent:number;present:number};habit_slope:{absent:number;present:number}}[]};
 site_shortcut?:{studies:number;sites:number;accuracy:number|null;majority_share:number|null};
 reporting_habit?:{finding:string;mention_share:number;sites:number;site_range:number[]|null}[];
 recalibration?:{note:string;arms:(Four&{key:string;calibration_slope:number;before:Four;fitted_slope:{mean:number;low:number;high:number;fits:number};minus_pooled:Pair|null})[]}|null;
 followup?:{note:string;beyond_report_within_fold:Record<string,Record<string,Stratum>>;detection:{omitted:Detection;unconfirmed:Detection};target_quality:Record<string,Quality>}|null;
 external?:{outcomes:Record<string,Record<string,ExternalArm>>;volumes:number;exams:number;note:string}|null;
 simulation?:Sim|null;simulation_recalibrated?:Sim|null};
type Sim={truth:string;studies:number|null;omission_shifts:number[];site_spreads:number[];expert_sizes:number[];replicates:number;methods:string[];cells:SimCell[];note:string;
  checks:{S1:{auc_range_between_methods:Stat|null;oracle_minus_binary_auc:Stat|null;calibration_slope:Record<string,Stat>};
   S2:{by_site_spread:{site_spread:number;forward_style_minus_forward_auc:Stat|null;forward_style_minus_pooled_auc:Stat|null;forward_style_minus_binary_auc:Stat|null}[]};
   S3:{by_expert_studies:{expert_studies:number;forward_macro_auc?:Stat;forward_brier?:Stat;pooled_macro_auc?:Stat;pooled_brier?:Stat;interval_coverage:Stat}[]};
   R?:{calibration_slope:Record<string,Stat>;by_site_spread:{site_spread:number;style_minus_pooled_auc:Stat|null;style_minus_pooled_brier:Stat|null;share_of_draws_style_ranks_better:number|null;pooled_change_in_brier:Stat|null;style_change_in_brier:Stat|null}[]}}};

const FINDINGS=['ACL','MCL','Medial Meniscus','Lateral Meniscus','Medial OA','Lateral OA','PF OA','Effusion','Synovitis',"Baker's",'Contusion','Fracture'];
const LANGUAGES:Record<string,string>={all:'All reports',en:'English',es:'Spanish',tr:'Turkish',hr:'Croatian',el:'Greek',de:'German',bg:'Bulgarian',nl:'Dutch',fr:'French',la:'Latin',bs:'Bosnian'};
const ARMS:Record<string,string>={binary:'Binary report targets (registered)',pooled:'Pooled reliability (registered, proposed)',forward:'Latent-truth loss',forward_style:'Latent-truth loss + reporting style',
 pooled_decompressed:'Pooled, line divided out',binary_decompressed:'Binary, line divided out',oracle:'True labels (upper bound)',gce:'Generalized cross-entropy',elr:'Early-learning regularization',coteaching:'Co-teaching'};
const SCORES:Record<string,string>={image_binary:'Images · binary head',image_pooled:'Images · pooled head',image_forward:'Images · latent-truth head',image_forward_style:'Images · latent-truth + style head',
 trust_style:'Report + reporting style (no images)',language_model_probability:'Language-model probability',fused_class_conditional:'Images + report',fused_style:'Images + report + reporting style',fused_style_recalibrated:'Images (recalibrated) + report + reporting style',image_forward_style_recalibrated:'Images · latent-truth + style head, recalibrated',
 binary_report_label:'Report read as yes/no',registered_target:'Registered reliability target',language_model_or_registered:'Language-model probability, else registered',trust_class_conditional:'Report state only (Bayes)'};
const num=(n:number|null|undefined,digits=3)=>n==null?'—':n.toFixed(digits);
const range=(i:Interval,digits=3)=>i&&i.length===2?`${i[0].toFixed(digits)} to ${i[1].toFixed(digits)}`:'—';
const pct=(n:number|null|undefined)=>n==null?'—':(n*100).toFixed(0)+'%';
const stat=(s:Stat|null|undefined,digits=3)=>s?`${s.mean.toFixed(digits)} ± ${s.sd.toFixed(digits)}`:'—';
/** A difference is called supported only when its interval excludes zero. */
function Against({interval,lowerIsBetter,digits=3}:{interval:Interval;lowerIsBetter:boolean;digits?:number}){
 if(!interval||interval.length!==2)return <>—</>;
 const better=lowerIsBetter?interval[1]<0:interval[0]>0,worse=lowerIsBetter?interval[0]>0:interval[1]<0;
 return <>{range(interval,digits)} <span className={`verdict ${better?'better':worse?'worse':''}`}>{better?'Better':worse?'Worse':'No supported difference'}</span></>;
}
function Beyond({stratum}:{stratum:Stratum|undefined}){
 if(!stratum||stratum.concordance==null)return <>—</>;
 const i=stratum.interval,above=!!i&&i[0]>=0.505,below=!!i&&i[1]<=0.495;   // judged on the two decimals that are shown
 return <>{stratum.concordance.toFixed(3)} <small>({range(i,2)})</small> <span className={`verdict ${above?'better':below?'worse':''}`}>{above?'Adds information':below?'Below chance':'Not shown'}</span></>;
}

function Theory({data}:{data:Trust}){
 const theory=data.theory!,agreement=theory.rank_agreement,line=theory.compression;
 return <section className="panel"><div className="section-title"><div><h2>Why the ranking did not move: a straight-line result</h2><p>If a report depends on the image only through the true finding, a head trained on any per-state target can only learn a stretched and shifted copy of the true probability.</p></div><span className="tag">THEORY · WRITTEN BEFORE THE CHECK</span></div>
  <p className="theory-line"><code>prediction(x) = B + A · P(truly present | x)</code> &nbsp; with A and B fixed by how reports are written, per finding. A straight line keeps the order of studies, so binary and pooled targets must rank alike. It also squeezes the pooled output towards the middle by the factor A.</p>
  <div className="audit-strip"><span>Rank agreement, binary against pooled: <strong>{num(agreement.binary_versus_pooled_mean)}</strong></span><span>Same method, different seed: <strong>{num(agreement.same_arm_mean)}</strong></span>
   <span>Expert label per unit of pooled output: <strong>{num(line.label_on_pooled_prediction_slope,2)}</strong> ({range(line.label_on_pooled_prediction_interval,2)})</span>
   <span>After dividing the line out: <strong>{num(line.label_on_standardised_prediction_slope,2)}</strong> ({range(line.label_on_standardised_prediction_interval,2)})</span></div>
  <div className="table-wrap"><table><thead><tr><th>FINDING</th><th>STRETCH A</th><th>SHIFT B</th><th>LABEL PER UNIT OF OUTPUT · THEORY (1/A)</th><th>MEASURED</th><th>RANK AGREEMENT · BINARY vs POOLED</th><th>SAME METHOD, NEW SEED</th></tr></thead><tbody>
   {theory.findings.map(row=><tr key={row.finding}><td><strong>{row.finding}</strong></td><td>{num(row.slope_A,2)}</td><td>{num(row.offset_B,2)}</td><td>{num(row.predicted_label_on_prediction_slope,2)}</td><td>{num(row.measured_label_on_prediction_slope,2)}</td><td>{num(row.binary_pooled_rank_correlation)}</td><td>{num(row.same_arm_rank_correlation)}</td></tr>)}
  </tbody></table></div>
  <p className="panel-note">Rank agreement is the Spearman correlation of held-out scores over all {data.studies?.toLocaleString()} studies. Prediction 1, ranking: binary and pooled agree at {num(agreement.binary_versus_pooled_mean,2)}, and one method agrees with itself at {num(agreement.same_arm_mean,2)} after only a change of random seed. Most of the disagreement between the two methods is therefore seed noise, which is why the registered comparison found no AUC difference. Prediction 2, squeezing: a stretch A below 1 means the pooled output is squeezed, so the expert label should rise by more than 1 per unit of output, and by exactly 1 once the line is divided out. Measured: above 1, but by less than the theory says, and below 1 after dividing the line out. The reason, written as the theory’s limit before the check, is that the head is also over-confident after 30 epochs. The two errors partly cancel in the pooled method.</p>
 </section>;
}

function Arms({data}:{data:Trust}){
 const order=['pooled','binary','forward','forward_style','pooled_decompressed','binary_decompressed'],arms=order.map(key=>data.arms!.find(a=>a.key===key)).filter(Boolean) as Arm[];
 const recalibrated=data.recalibration,excludesZero=(i:Interval)=>!!i&&i.length===2&&(i[0]>0||i[1]<0);
 const differing=arms.filter(a=>a.minus_pooled&&(excludesZero(a.minus_pooled.brier)||excludesZero(a.minus_pooled.macro_auc))).map(a=>ARMS[a.key]);
 const after=recalibrated?.arms.map(a=>a.brier)||[];
 return <>
  <section className="panel"><div className="section-title"><div><h2>Training on the latent truth instead of a fixed target</h2><p>Same image features, folds, seeds and classifier head. The loss asks which true state best explains the report, using how often experts found each report state right or wrong.</p></div><span className="tag">{data.expert_studies} EXPERT STUDIES · {data.seeds?.length} SEEDS</span></div>
   <div className="table-wrap"><table><thead><tr><th>METHOD</th><th>MACRO AUC</th><th>BRIER</th><th>CALIBRATION ERROR</th><th>CALIBRATION SLOPE</th><th>METHOD − POOLED (BRIER)</th><th>METHOD − POOLED (AUC)</th></tr></thead><tbody>
    {arms.map(arm=><tr key={arm.key} className={arm.key==='pooled'?'proposed-row':''}><td><strong>{ARMS[arm.key]||arm.key}</strong></td><td>{num(arm.macro_auc)}</td><td>{num(arm.brier,4)}</td><td>{num(arm.ece)}</td><td>{num(arm.calibration_slope,2)} <small>({range(arm.calibration_slope_interval,2)})</small></td>
     <td>{arm.minus_pooled?<Against interval={arm.minus_pooled.brier} lowerIsBetter digits={4}/>:'Reference'}</td><td>{arm.minus_pooled?<Against interval={arm.minus_pooled.macro_auc} lowerIsBetter={false}/>:'Reference'}</td></tr>)}
   </tbody></table></div>
   <p className="panel-note">{differing.length?`Different from the registered pooled method beyond chance: ${differing.join(', ')}.`:'Honest result: on these expert studies none of the new methods differs from the registered pooled method beyond chance, in Brier score or in AUC.'} The new losses give strongly over-confident outputs (slope near 0.3), the binary method is over-confident too, and the pooled method is the only one near 1. A calibration slope of 1 is ideal; below 1 the output is over-confident. Intervals resample connected scanner groups. “Line divided out” applies the straight-line result to the registered heads without retraining. Control: re-scoring the saved registered heads reproduces the stored predictions to within {Math.max(...Object.values(data.control?.max_abs_prediction_difference||{x:0})).toExponential(0)}.</p></section>
  {recalibrated&&<section className="panel"><div className="section-title"><div><h2>Follow-up: every method recalibrated on expert studies</h2><p>One slope, one intercept and small per-finding offsets, fitted on expert studies outside the test fold, then applied to the test fold.</p></div><span className="tag">ADDED AFTER FIRST RESULTS</span></div>
   <div className="table-wrap"><table><thead><tr><th>METHOD</th><th>FITTED SLOPE</th><th>BRIER BEFORE</th><th>BRIER AFTER</th><th>CALIBRATION ERROR AFTER</th><th>MACRO AUC AFTER</th><th>METHOD − POOLED (BRIER)</th><th>METHOD − POOLED (AUC)</th></tr></thead><tbody>
    {recalibrated.arms.map(arm=><tr key={arm.key} className={arm.key==='pooled'?'proposed-row':''}><td><strong>{ARMS[arm.key]||arm.key}</strong></td><td>{num(arm.fitted_slope.mean,2)} <small>({num(arm.fitted_slope.low,2)} to {num(arm.fitted_slope.high,2)})</small></td><td>{num(arm.before.brier,4)}</td><td>{num(arm.brier,4)}</td><td>{num(arm.ece)}</td><td>{num(arm.macro_auc)}</td>
     <td>{arm.minus_pooled?<Against interval={arm.minus_pooled.brier} lowerIsBetter digits={4}/>:'Reference'}</td><td>{arm.minus_pooled?<Against interval={arm.minus_pooled.macro_auc} lowerIsBetter={false}/>:'Reference'}</td></tr>)}
   </tbody></table></div>
   <p className="panel-note">A fitted slope below 1 means the head was over-confident and had to be pulled towards the middle; above 1 it was squeezed and had to be stretched, which is what the straight-line result predicts for the pooled method. After this one small correction the Brier scores of all methods lie between {num(Math.min(...after),3)} and {num(Math.max(...after),3)}: on 58 expert studies, how the expert labels are used (soft targets, a noise-aware loss, or a correction afterwards) makes no measurable difference. The bracket is the range over folds and seeds. This follow-up was decided after the first results were seen. The correction is fitted on expert studies from scanner groups the head has seen and applied to groups it has not, so it can be optimistic.</p></section>}
 </>;
}

function Missed({data}:{data:Trust}){
 const followup=data.followup,[grouping,setGrouping]=useState(followup?'corrected':'declared');
 const beyond=grouping==='corrected'&&followup?followup.beyond_report_within_fold:data.beyond_report!,quality:Record<string,Quality>={...data.target_quality!,...(followup?.target_quality||{})},detection=data.detection!;
 const scoreRows=['fused_style_recalibrated','fused_style','fused_class_conditional','image_forward_style','image_forward','image_pooled','image_binary','trust_style','language_model_probability','registered_target'].filter(key=>beyond[key]);
 const qualityRows=['fused_style_recalibrated','fused_style','fused_class_conditional','trust_style','trust_class_conditional','registered_target','language_model_or_registered','binary_report_label','image_forward_style'].filter(key=>quality[key]);
 const hits=(d:Detection,key:string,size:string)=>d.top_hits[key]?.[size];
 return <>
  <section className="panel"><div className="section-title"><div><h2>Does a score know more than the report says?</h2><p>Within one finding and one report state, every report-based target gives all studies the same value. This asks whether a score still puts the truly present cases first.</p></div>{followup?<div className="segmented">{[['corrected','Corrected grouping'],['declared','As first declared']].map(([key,name])=><button key={key} className={key===grouping?'selected':''} onClick={()=>setGrouping(key)}>{name}</button>)}</div>:<span className="tag">0.50 = NOTHING BEYOND THE REPORT</span>}</div>
   <div className="table-wrap"><table><thead><tr><th>SCORE</th><th>ALL REPORT STATES</th><th>REPORT SILENT (UNMENTIONED)</th><th>REPORT SAYS PRESENT</th></tr></thead><tbody>
    {scoreRows.map(key=><tr key={key} className={key==='fused_style'?'proposed-row':''}><td><strong>{SCORES[key]||key}</strong></td><td><Beyond stratum={beyond[key].all_states}/></td><td><Beyond stratum={beyond[key].unmentioned}/></td><td><Beyond stratum={beyond[key].present}/></td></tr>)}
   </tbody></table></div>
   <p className="panel-note">Chance that a truly present case is scored above a truly absent one with the same finding and report state, on the expert studies ({beyond.fused_style?.all_states.pairs.toLocaleString()} pairs overall, {beyond.fused_style?.unmentioned.pairs.toLocaleString()} where the report is silent); 0.50 means the score knows nothing beyond the report. “Adds information” needs the whole 95% interval above 0.50. {grouping==='corrected'?'Result: every image model adds information where the report is silent, the registered binary one included, so this ability does not depend on the new loss. Reporting style without images and the language-model probability do not. Cases are compared inside one fold, because trust values are estimated once per fold.':'This is the grouping written before the analysis. It pools the five folds, which pushes every report-derived value below 0.50 (the registered target itself lands near 0.28) because each fold’s values are estimated from the other folds’ experts. The corrected grouping removes that artefact; both are kept for the record.'} All scores come from models and estimates that did not see the study’s fold.</p></section>
  <>
   <section className="panel"><div className="section-title"><div><h2>How well each trust value matches the experts</h2><p>Each value as a probability that the finding is truly present.</p></div></div>
    <div className="table-wrap"><table><thead><tr><th>VALUE</th><th>MACRO AUC</th><th>VALUE − REGISTERED (AUC)</th><th>BRIER</th><th>VALUE − REGISTERED (BRIER)</th></tr></thead><tbody>
     {qualityRows.map(key=><tr key={key} className={key==='registered_target'?'proposed-row':''}><td><strong>{SCORES[key]||key}</strong></td><td>{num(quality[key].macro_auc)}</td><td>{quality[key].minus_registered?<Against interval={quality[key].minus_registered!.macro_auc} lowerIsBetter={false}/>:'Reference'}</td><td>{num(quality[key].brier,4)}</td><td>{quality[key].minus_registered?<Against interval={quality[key].minus_registered!.brier} lowerIsBetter digits={4}/>:'Reference'}</td></tr>)}
    </tbody></table></div>
    <p className="panel-note">These values use the report, so they score far higher than image-only models; they show how much a report-derived label can be trusted, not how well an MRI is read. Adding image evidence to the report ranks the truth better than the registered table. As first built it was over-confident and had a worse Brier score; with recalibrated image probabilities (a follow-up added after the first results) the Brier score is no longer worse.</p></section>
   <section className="panel"><div className="section-title"><div><h2>Checking the Second look list on expert studies</h2><p>Expected true cases among the highest-ranked cells.</p></div></div>
    <div className="table-wrap"><table><thead><tr><th>LIST</th><th>RANKED BY</th><th>TOP 10</th><th>TOP 20</th><th>TOP 40</th></tr></thead><tbody>
     {([['Missed by the report',detection.omitted],['Stated, truly absent',detection.unconfirmed]] as [string,Detection][]).flatMap(([name,d])=>[
      <tr key={name+'ours'} className="proposed-row"><td><strong>{name}</strong></td><td>Images + report + style</td>{['10','20','40'].map(size=><td key={size}>{num(hits(d,'fused_style',size),1)}</td>)}</tr>,
      followup&&<tr key={name+'recal'}><td/><td>Same, images recalibrated</td>{['10','20','40'].map(size=><td key={size}>{num(hits(name.startsWith('Missed')?followup.detection.omitted:followup.detection.unconfirmed,'fused_style_recalibrated',size),1)}</td>)}</tr>,
      <tr key={name+'image'}><td/><td>Images only</td>{['10','20','40'].map(size=><td key={size}>{num(hits(d,'image_forward_style',size),1)}</td>)}</tr>,
      <tr key={name+'target'}><td/><td>Registered target</td>{['10','20','40'].map(size=><td key={size}>{num(hits(d,'registered_target',size),1)}</td>)}</tr>,
      <tr key={name+'chance'}><td/><td>Chance ({pct(d.base_rate)} of {d.cells} cells)</td>{[10,20,40].map(size=><td key={size}>{num(d.base_rate==null?null:size*d.base_rate,1)}</td>)}</tr>])}
    </tbody></table></div>
    <p className="panel-note">{detection.note}.</p></section>
  </>
 </>;
}

function Atlas({data}:{data:Trust}){
 const atlas=data.atlas!,studies=(language:string)=>atlas.rows.find(r=>r.language===language)!.studies,every=[...new Set(atlas.rows.map(r=>r.language))];
 const small=every.filter(language=>studies(language)<30),languages=every.filter(language=>studies(language)>=30).sort((a,b)=>(a==='all'?-1:b==='all'?1:(atlas.rows.find(r=>r.language===b)!.studies-atlas.rows.find(r=>r.language===a)!.studies)));
 const cell=(language:string,finding:string)=>atlas.rows.find(r=>r.language===language&&r.finding===finding);
 const habit=data.reporting_habit||[],shortcut=data.site_shortcut,style=data.estimates?.style_coefficients||[];
 const mean=(pick:(c:typeof style[number])=>number)=>style.length?style.reduce((sum,c)=>sum+pick(c),0)/style.length:null;
 return <>
  <section className="panel"><div className="section-title"><div><h2>Omission atlas: how often a present finding goes unmentioned</h2><p>Model estimate over all {data.studies?.toLocaleString()} studies, by report language. Darker means more often left out.</p></div><span className="tag">MODEL ESTIMATE · NOT EXPERT-VERIFIED PER LANGUAGE</span></div>
   <div className="table-wrap"><table className="heat-table"><thead><tr><th>REPORT LANGUAGE</th><th>STUDIES</th>{FINDINGS.map(f=><th key={f}>{f.toUpperCase()}</th>)}</tr></thead><tbody>
    {languages.map(language=><tr key={language} className={language==='all'?'proposed-row':''}><td><strong>{LANGUAGES[language]||language}</strong></td><td>{cell(language,'ACL')?.studies.toLocaleString()}</td>{FINDINGS.map(f=><HeatCell key={f} value={cell(language,f)?.model_omission_rate} low={0} high={1}/>)}</tr>)}
    <tr><td><strong>Check · experts, counted</strong></td><td>{data.expert_studies}</td>{atlas.expert_check.map(c=><td className="heat" key={c.finding} title={`${c.expert_positives} truly present · 95% interval ${range(c.expert_interval,2)}`}>{num(c.expert_omission_rate,2)}</td>)}</tr>
    <tr><td><strong>Check · model, same studies</strong></td><td>{data.expert_studies}</td>{atlas.expert_check.map(c=><td className="heat" key={c.finding}>{num(c.model_rate_expert_studies,2)}</td>)}</tr>
    <tr><td><strong>Truly present cases behind the check</strong></td><td/>{atlas.expert_check.map(c=><td className="heat" key={c.finding}>{c.expert_positives}</td>)}</tr>
   </tbody></table></div>
   <p className="panel-note">{atlas.note}. The last three rows check the model against a plain count on the expert studies: with a handful of truly present cases per finding, only large differences are meaningful.{small.length>0&&` Left out for having fewer than 30 studies: ${small.map(language=>`${LANGUAGES[language]||language} (${studies(language)})`).join(', ')}.`}</p></section>
  <section className="panel"><div className="section-title"><div><h2>Reporting style differs between sites</h2><p>Share of reports that mention each finding at all, across the {habit[0]?.sites} scanner groups with at least 40 studies.</p></div></div>
   <div className="table-wrap"><table><thead><tr><th>FINDING</th><th>MENTIONED IN ALL REPORTS</th><th>LOWEST SITE</th><th>MEDIAN SITE</th><th>HIGHEST SITE</th></tr></thead><tbody>
    {habit.map(row=><tr key={row.finding}><td><strong>{row.finding}</strong></td><td>{pct(row.mention_share)}</td><td>{pct(row.site_range?.[0])}</td><td>{pct(row.site_range?.[1])}</td><td>{pct(row.site_range?.[2])}</td></tr>)}
   </tbody></table></div>
   <div className="audit-strip"><span>Effect of a thorough report on mentioning a finding that is absent: <strong>{num(mean(c=>c.thoroughness_slope.absent),2)}</strong></span><span>that is present: <strong>{num(mean(c=>c.thoroughness_slope.present),2)}</strong></span>
    <span>Effect of site habit, absent: <strong>{num(mean(c=>c.habit_slope.absent),2)}</strong></span><span>present: <strong>{num(mean(c=>c.habit_slope.present),2)}</strong></span></div>
   <p className="panel-note">This spread is why silence cannot mean the same thing everywhere, and it is what the reporting-style model uses: how many of the other eleven findings the report mentions, and how often the site mentions this finding. The numbers above are log-odds slopes averaged over folds; positive means the finding is mentioned more often.{shortcut?.accuracy!=null&&` Caution: a linear probe names the scanner group from the frozen image features in ${pct(shortcut.accuracy)} of ${shortcut.studies.toLocaleString()} studies (${shortcut.sites} groups; always guessing the largest gives ${pct(shortcut.majority_share)}), so an image model can also learn site habits instead of anatomy.`}</p></section>
 </>;
}

function Simulation({first,recalibrated}:{first:Sim;recalibrated?:Sim|null}){
 const [mode,setMode]=useState('trained'),data=mode==='recalibrated'&&recalibrated?recalibrated:first,suffix=mode==='recalibrated'&&recalibrated?'_recalibrated':'';
 const [spread,setSpread]=useState(first.site_spreads[first.site_spreads.length-1]),[experts,setExperts]=useState(first.expert_sizes[0]),[measure,setMeasure]=useState<'macro_auc'|'brier'>('macro_auc');
 const cells=data.cells.filter(c=>c.site_spread===spread&&c.expert_studies===experts).sort((a,b)=>a.omission_shift-b.omission_shift);
 const lines=[['forward_style','Latent truth + style'],['pooled','Pooled (registered)'],['binary','Binary targets']].map(([key,name])=>[key+suffix,name]).filter(([key])=>cells[0]?.methods[key]);
 const values=cells.flatMap(c=>lines.map(([key])=>c.methods[key][measure].mean)),low=Math.floor(Math.min(...values)*50)/50,high=Math.ceil(Math.max(...values)*50)/50;
 const ticks=Array.from({length:Math.round((high-low)/0.02)+1},(_,i)=>+(low+i*0.02).toFixed(2)),yTicks=ticks.length>7?ticks.filter((_,i)=>i%2===0||i===ticks.length-1):ticks;
 const order=['oracle','forward_style','forward','pooled','pooled_decompressed','binary','gce','elr','coteaching'].map(m=>m+suffix).filter(m=>data.methods.includes(m)),checks=first.checks;
 const label=(m:string)=>ARMS[m.replace('_recalibrated','')]||m,follow=recalibrated?.checks.R;
 return <>
  <section className="panel"><div className="section-title"><div><h2>Simulation with a known truth</h2><p>Real images of all {data.studies?.toLocaleString()} studies; a known truth; synthetic four-state reports with controlled omission and site habits. Every method is scored against the truth on every study.</p></div>
    <div className="segmented">{(['macro_auc','brier'] as const).map(key=><button key={key} className={key===measure?'selected':''} onClick={()=>setMeasure(key)}>{key==='macro_auc'?'Ranking (AUC)':'Brier'}</button>)}</div></div>
   {recalibrated&&<div className="toolbar second-look-filters"><div className="segmented">{[['trained','As trained'],['recalibrated','After recalibration on expert studies']].map(([key,name])=><button key={key} className={key===mode?'selected':''} onClick={()=>setMode(key)}>{name}</button>)}</div><span>{mode==='recalibrated'?'Follow-up added after the first grid · same synthetic draws':'First grid, as declared'}</span></div>}
   <div className="toolbar second-look-filters"><div className="filter-row">
    <label>Difference between sites<select value={spread} onChange={e=>setSpread(Number(e.target.value))}>{data.site_spreads.map(v=><option key={v} value={v}>{v===0?'None':v===1?'Moderate':v===2?'Strong':v}</option>)}</select></label>
    <label>Expert-read studies<select value={experts} onChange={e=>setExperts(Number(e.target.value))}>{data.expert_sizes.map(v=><option key={v} value={v}>{v}</option>)}</select></label></div><span>{data.replicates} synthetic draws per setting</span></div>
   <div className="validation-grid inner">
    <LineChart title={`${measure==='macro_auc'?'Macro AUC':'Brier score'} against the known truth, by omission level`} series={lines.map(([key,name])=>({key,name,points:cells.map(c=>({x:c.omission_shift,y:c.methods[key][measure].mean}))}))}
     xLabel="Extra omission of findings that are present (0 = as in the real reports)" yLabel={measure==='macro_auc'?'Macro AUC':'Brier'} xTicks={data.omission_shifts} yTicks={yTicks} snap formatX={v=>String(v)} formatY={v=>v.toFixed(2)} describeX={v=>`Omission level ${v} · exact values in the table`}/>
    <div className="table-wrap"><table><thead><tr><th>METHOD</th>{cells.map(c=><th key={c.omission_shift}>OMISSION {c.omission_shift} · {pct(c.omission_rate)} LEFT OUT</th>)}</tr></thead><tbody>
     {order.map(method=><tr key={method} className={method.startsWith('forward_style')?'proposed-row':''}><td><strong>{label(method)}</strong></td>{cells.map(c=><td key={c.omission_shift}>{stat(c.methods[method]?.[measure])}</td>)}</tr>)}
    </tbody></table></div>
   </div>
   <p className="panel-note">Mean ± standard deviation over synthetic draws; this is spread between draws, not a confidence interval. “Left out” is the share of truly present findings the synthetic report does not mention. {data.truth} is used as the truth, so the truth is known for every study, unlike the 58 expert studies of the real evaluation. It is a simulation: it shows what each method does when the reporting model is right, not what happens in a hospital.</p></section>
  <section className="panel"><div className="section-title"><div><h2>The three predictions written before the simulation</h2></div><span className="tag">DECLARED IN ADVANCE</span></div>
   <div className="table-wrap"><table><thead><tr><th>PREDICTION</th><th>WHAT WAS MEASURED</th><th>VALUE</th></tr></thead><tbody>
    <tr><td rowSpan={2}><strong>1 · No site differences: report-trained methods rank alike</strong></td><td>Largest AUC gap between report-trained methods</td><td>{stat(checks.S1.auc_range_between_methods)}</td></tr>
    <tr><td>True labels − binary targets (AUC)</td><td>{stat(checks.S1.oracle_minus_binary_auc)}</td></tr>
    {checks.S2.by_site_spread.map((row,i)=><tr key={row.site_spread}>{i===0&&<td rowSpan={checks.S2.by_site_spread.length}><strong>2 · With site differences, modelling reporting style improves ranking</strong></td>}<td>Site difference {row.site_spread}: style − no style · style − pooled · style − binary (AUC)</td><td>{stat(row.forward_style_minus_forward_auc)} · {stat(row.forward_style_minus_pooled_auc)} · {stat(row.forward_style_minus_binary_auc)}</td></tr>)}
    {checks.S3.by_expert_studies.map((row,i)=><tr key={row.expert_studies}>{i===0&&<td rowSpan={checks.S3.by_expert_studies.length}><strong>3 · More expert studies improve calibration, not ranking</strong></td>}<td>{row.expert_studies} expert studies: latent-truth AUC · Brier · interval coverage of the trust estimates</td><td>{stat(row.forward_macro_auc)} · {stat(row.forward_brier)} · {pct(row.interval_coverage.mean)}</td></tr>)}
   </tbody></table></div>
   <p className="panel-note">Result. Prediction 1 did not hold: even without site differences the methods do not rank alike. The gap between them is several times the spread between draws, and training on the latent truth ranks better than binary or pooled targets in every setting, because a noisier target wastes more of the training data. The straight-line result describes unlimited data, not {first.studies?.toLocaleString()} studies. Prediction 2 held: modelling reporting style adds nothing when sites write alike and helps more the more they differ. Prediction 3 held, with small effects. As trained, the pooled method has the best Brier score of the report-trained methods. {first.note}</p></section>
  {follow&&<section className="panel"><div className="section-title"><div><h2>Follow-up: the same simulation with every method recalibrated</h2><p>The correction used on the real expert studies, fitted on the synthetic expert studies outside each fold. Same synthetic draws as above.</p></div><span className="tag">ADDED AFTER THE FIRST GRID</span></div>
   <div className="table-wrap"><table><thead><tr><th>DIFFERENCE BETWEEN SITES</th><th>STYLE − POOLED (AUC)</th><th>DRAWS WHERE STYLE RANKS BETTER</th><th>STYLE − POOLED (BRIER)</th><th>CHANGE IN BRIER: STYLE</th><th>CHANGE IN BRIER: POOLED</th></tr></thead><tbody>
    {follow.by_site_spread.map(row=><tr key={row.site_spread}><td><strong>{row.site_spread===0?'None':row.site_spread===1?'Moderate':'Strong'}</strong></td><td>{stat(row.style_minus_pooled_auc)}</td><td>{pct(row.share_of_draws_style_ranks_better)}</td><td>{stat(row.style_minus_pooled_brier,4)}</td><td>{stat(row.style_change_in_brier,4)}</td><td>{stat(row.pooled_change_in_brier,4)}</td></tr>)}
   </tbody></table></div>
   <div className="audit-strip">{Object.entries(follow.calibration_slope).map(([key,value])=><span key={key}>Calibration slope after recalibration, {(ARMS[key.replace('_recalibrated','')]||key).toLowerCase()}: <strong>{num(value.mean,2)}</strong></span>)}</div>
   <p className="panel-note">“Style” is the latent-truth loss with reporting style; both methods are recalibrated. Negative Brier differences favour it. Result: once every method gets the same correction, the latent-truth method keeps its better ranking and its Brier score is no longer worse than the pooled method’s; the pooled method itself barely changes, as predicted. Slopes move towards 1 but stay below it, because the correction is fitted on sites the head has seen and applied to sites it has not. On the 58 real expert studies the same comparison shows no supported difference: the gain seen here, about {num(follow.by_site_spread[0]?.style_minus_pooled_auc?.mean,2)} to {num(follow.by_site_spread[follow.by_site_spread.length-1]?.style_minus_pooled_auc?.mean,2)} AUC, is smaller than what 58 studies can resolve.</p></section>}
 </>;
}

function ExternalCheck({data}:{data:NonNullable<Trust['external']>}){
 const names:Record<string,string>={any_injury_vs_healthy:'Any ACL injury vs healthy',complete_rupture_vs_healthy:'Complete rupture vs healthy'};
 const arms=['pooled','binary','forward','forward_style'];
 return <section className="panel"><div className="section-title"><div><h2>The new heads at the external hospital</h2><p>ACL on the {data.volumes} KneeMRI volumes, unchanged models, same rule as the earlier external validation.</p></div><span className="tag">EXTERNAL · ZERO-SHOT</span></div>
  <div className="table-wrap"><table><thead><tr><th>METHOD</th>{Object.keys(names).filter(k=>data.outcomes[k]).flatMap(k=>[<th key={k}>{names[k].toUpperCase()} · AUC</th>,<th key={k+'d'}>POOLED − METHOD</th>])}</tr></thead><tbody>
   {arms.filter(arm=>data.outcomes.any_injury_vs_healthy?.[arm]).map(arm=><tr key={arm} className={arm==='pooled'?'proposed-row':''}><td><strong>{ARMS[arm]||arm}</strong></td>
    {Object.keys(names).filter(k=>data.outcomes[k]).flatMap(k=>{const row=data.outcomes[k][arm],i=row?.reference_minus_arm_interval;
     return [<td key={k}>{num(row?.auc)} <small>({range(row?.auc_interval)})</small></td>,<td key={k+'d'}>{arm==='pooled'?'Reference':<>{range(i)} <span className={`verdict ${i&&i[1]<0?'better':i&&i[0]>0?'worse':''}`}>{i&&i[1]<0?'Method better':i&&i[0]>0?'Method worse':'No supported difference'}</span></>}</td>]})}</tr>)}
  </tbody></table></div>
  <p className="panel-note">{data.note}. Intervals resample whole exams.</p></section>;
}

export function TrustPanels({data}:{data:Trust}){
 const [view,setView]=useState('Theory and training');
 if(!data.available||!data.arms||!data.theory||!data.beyond_report||!data.target_quality||!data.detection||!data.atlas)return <section className="panel"><div className="empty"><FlaskConical size={30}/><h3>Label-trust study not available</h3><p>This analysis has not been run on this machine yet.</p></div></section>;
 const silent=data.detection.omitted,fused=(data.followup?.beyond_report_within_fold||data.beyond_report).fused_style?.unmentioned,agreement=data.theory.rank_agreement,views=['Theory and training','Missed findings','Reporting style',...(data.simulation?['Simulation']:[])];
 return <>
  <div className="stats validation-stats">
   <div className="stat"><div className="stat-top">Binary and pooled rank alike<ShieldCheck size={17}/></div><strong>{num(agreement.binary_versus_pooled_mean,2)}</strong><small>Rank agreement · same method with a new seed: {num(agreement.same_arm_mean,2)}</small></div>
   <div className="stat"><div className="stat-top">Present although unmentioned<Microscope size={17}/></div><strong>{pct(silent.base_rate)}</strong><small>{silent.positives} of {silent.cells} unmentioned findings on expert studies</small></div>
   <div className="stat"><div className="stat-top">Ranking where the report is silent<ScanSearch size={17}/></div><strong>{num(fused?.concordance,2)}</strong><small>95% interval {range(fused?.interval,2)} · 0.50 = nothing beyond the report</small></div>
   <div className="stat"><div className="stat-top">Studies scored out of fold<Layers size={17}/></div><strong>{data.studies?.toLocaleString()}</strong><small>{data.expert_studies} expert-read · {data.independent_groups} independent scanner groups</small></div>
  </div>
  <div className="validation-bar sub"><div className="segmented">{views.map(name=><button key={name} className={name===view?'selected':''} onClick={()=>setView(name)}>{name}</button>)}</div></div>
  {view==='Theory and training'&&<><Theory data={data}/><Arms data={data}/>{data.external&&<ExternalCheck data={data.external}/>}</>}
  {view==='Missed findings'&&<Missed data={data}/>}
  {view==='Reporting style'&&<Atlas data={data}/>}
  {view==='Simulation'&&data.simulation&&<Simulation first={data.simulation} recalibrated={data.simulation_recalibrated}/>}
 </>;
}
