'use client';
import {useEffect,useState} from 'react';
import {FlaskConical,Globe,Layers,Microscope,ShieldCheck} from 'lucide-react';
import {getJSON} from '../lib/api';

type Four={macro_auc:number;worst_finding_auc:number;brier:number;ece:number};
type Interval=number[]|null|undefined;
type BaselineRow={key:string;name:string;reference:string|null;seed_ensemble:Four;per_seed_macro_auc:number[];pooled_minus_baseline:{brier:Interval;macro_auc:Interval}};
type ExternalArm={n:number;positives:number;auc:number;brier:number;ece:number;mean_probability:number;sensitivity_at_half:number|null;specificity_at_half:number|null;auc_interval?:number[];brier_interval?:number[];reference_minus_arm_interval?:number[];reference_minus_arm_brier_interval?:number[]};
type Validation={experiment_id:string;status:string;
 baselines:{available:boolean;rows?:BaselineRow[];reference?:Record<string,Four>;protocol?:string;control_max_difference?:number;expert_studies?:number;seeds?:number[]};
 depth:{available:boolean;reference?:Record<string,Four>;pooling?:(Four&{pooling:number|string;registered:boolean})[];pooling_note?:string;
  efficiency?:{expert_studies_for_reliability:number;all_available:boolean;repeats:number;macro_auc:{mean:number;sd:number};brier:{mean:number;sd:number};ece:{mean:number;sd:number}}[];efficiency_note?:string;
  image_informed?:{seed_ensemble:Four;minus_pooled:{brier:Interval;macro_auc:Interval};minus_binary:{brier:Interval;macro_auc:Interval};note:string}};
 external:{available:boolean;dataset?:{name:string;doi:string;licence:string;volumes:number;exams:number;sequence:string;diagnosis_counts:Record<string,number>};input?:string;
  outcomes?:Record<string,Record<string,ExternalArm>>;sensitivity?:{variant:string;assumed_field_of_view_mm:number;reversed_slices:boolean;auc:Record<string,number>}[];
  internal_reference?:{expert_studies_with_sequence:number;arms:Record<string,Record<string,ExternalArm>>};in_domain_probe?:ExternalArm&{note:string};
  literature?:{source:string;setting:string;auc:number;interval:number[]|null;comparable:string}[];limits?:string[];excluded_arms?:Record<string,string>}};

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

export function ValidationPanels(){
 const [data,setData]=useState<Validation|null>(null),[error,setError]=useState(''),[view,setView]=useState('External validation');
 useEffect(()=>{let active=true;getJSON<Validation>('/validation').then(d=>{if(active)setData(d)}).catch(e=>{if(active)setError((e as Error).message)});return()=>{active=false}},[]);
 if(error)return <div role="alert" className="alert error">{error}</div>;
 if(!data)return <section className="panel"><div className="empty"><p>Loading saved validation results…</p></div></section>;
 return <>
  <div className="validation-bar"><div className="segmented">{['External validation','State-of-the-art comparison','Method depth'].map(name=><button key={name} className={name===view?'selected':''} onClick={()=>setView(name)}>{name}</button>)}</div><span className="status">{data.status}</span></div>
  {view==='External validation'&&<External data={data.external}/>}
  {view==='State-of-the-art comparison'&&<Baselines data={data.baselines}/>}
  {view==='Method depth'&&<Depth data={data.depth}/>}
 </>;
}
