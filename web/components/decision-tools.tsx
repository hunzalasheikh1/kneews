'use client';
import {useEffect,useState} from 'react';
import {ChevronRight,Gauge,Layers,ListChecks,SlidersHorizontal} from 'lucide-react';
import {getJSON} from '../lib/api';
import {LineChart} from './validation-charts';

const pct=(n:number|null|undefined,digits=0)=>n==null?'—':(n*100).toFixed(digits)+'%';
const span=(v:number[]|null|undefined)=>v?`${pct(v[0])} to ${pct(v[1])}`:'—';
const short=(id:string)=>id.slice(-14);
const LANGUAGES:Record<string,string>={en:'English',es:'Spanish',tr:'Turkish',hr:'Croatian',el:'Greek',de:'German',bg:'Bulgarian',nl:'Dutch',fr:'French',la:'Latin',bs:'Bosnian'};
/** Fetch that keeps the previous answer on screen while the next one loads. */
function useSaved<T>(path:string){
 const [data,setData]=useState<T|null>(null),[error,setError]=useState(''),[loading,setLoading]=useState(true);
 useEffect(()=>{let active=true;setLoading(true);const timer=setTimeout(()=>getJSON<T>(path).then(d=>{if(active){setData(d);setError('')}}).catch(e=>{if(active)setError((e as Error).message)}).finally(()=>{if(active)setLoading(false)}),200);
  return()=>{active=false;clearTimeout(timer)}},[path]);
 return {data,error,loading};
}
const Unavailable=({name,error}:{name:string;error:string})=><section className="panel"><div className="empty"><h3>{name} is not available</h3><p>{error||'Loading…'}</p></div></section>;

/* ---------- Read planner ---------- */
type Spread={mean:number;sd:number};
type Arm={weighted_error:Spread;error:Spread;interval_width:Spread};
type Cell={omission_shift:number;expert_reads:number;draws:number;planned:Arm;random:Arm;share_of_draws_planned_lower_weighted_error:number;share_of_draws_planned_lower_error:number};
type Score={planned:number;random:number;planned_minus_random:{mean:number;low:number;high:number};share_of_splits_planned_lower:number};
type Planner={budget:number;candidates:number;expert_studies:number;mean_half_width_now:number;curve:{reads:number;planned:number;random:number}[];note:string;
 rows:{rank:number;study_id:string;language:string;site:string;share_of_remaining_uncertainty:number;informs:{finding:string;state:string;expert_reads_so_far:number}[]}[];
 thin_entries:{finding:string;state:string;expert_reads:number;share_of_report_cells:number}[];
 experiment:{simulation:{cells:Cell[];note:string};replay:{splits:number;pool:number;chosen:number;test:number;brier:Score;log_loss:Score};note:string}|null};

export function ReadPlanner({openStudy}:{openStudy:(id:string)=>void}){
 const [budget,setBudget]=useState(50),{data,error,loading}=useSaved<Planner>(`/read-planner?budget=${budget}`);
 if(!data)return <Unavailable name="The read planner" error={error}/>;
 const last=data.curve[data.curve.length-1],now=data.mean_half_width_now,ticks=data.curve.map(c=>c.reads),lowest=Math.floor(last.planned*20)/20;
 return <>
  <div className="stats validation-stats">
   <div className="stat"><div className="stat-top">Trust interval today<Gauge size={17}/></div><strong>±{pct(now,1)}</strong><small>Average half-width of the trust table from {data.expert_studies} expert reads</small></div>
   <div className="stat"><div className="stat-top">After {last.reads} planned reads<ListChecks size={17}/></div><strong>±{pct(now*last.planned,1)}</strong><small>Expected, {pct(1-last.planned)} narrower than today</small></div>
   <div className="stat"><div className="stat-top">After {last.reads} random reads<Layers size={17}/></div><strong>±{pct(now*last.random,1)}</strong><small>Expected, {pct(1-last.random)} narrower than today</small></div>
   <div className="stat"><div className="stat-top">Studies to choose from<Layers size={17}/></div><strong>{data.candidates.toLocaleString()}</strong><small>Report-only studies, chosen by their report alone</small></div>
  </div>
  <section className="panel">
   <div className="section-title"><div><h2>Which studies should an expert read next?</h2><p>Pick how many reads you can afford. The plan favours studies whose report states are common in the data but thin on expert reads.</p></div>
    <label className="range-row">Reads<input type="range" min={10} max={300} step={10} value={budget} onChange={e=>setBudget(Number(e.target.value))}/><strong>{budget}</strong></label></div>
   <div className="validation-grid tool-grid"><div>
    <LineChart title="Expected width of the trust intervals against the number of new reads" xLabel="New expert reads" yLabel="Interval width, today = 1" xTicks={ticks.length>8?ticks.filter((_,i)=>i%Math.ceil(ticks.length/8)===0||i===ticks.length-1):ticks}
     yTicks={[lowest,(lowest+1)/2,1]} formatY={v=>v.toFixed(2)} series={[{key:'planned',name:'Planned',points:data.curve.map(c=>({x:c.reads,y:c.planned}))},{key:'random',name:'Random',points:data.curve.map(c=>({x:c.reads,y:c.random}))}]}/>
    <p className="panel-note">{data.note}</p></div>
    <div className="table-wrap"><table className="compact-table"><thead><tr><th>THINNEST TRUST VALUES</th><th>EXPERT READS</th><th>SHARE OF REPORT CELLS</th></tr></thead><tbody>
     {data.thin_entries.map(t=><tr key={t.finding+t.state}><td><strong>{t.finding}</strong> · <span className={'state '+t.state}>{t.state}</span></td><td>{t.expert_reads}</td><td>{pct(t.share_of_report_cells,1)}</td></tr>)}</tbody></table></div></div>
   <div className="table-wrap"><table className="compact-table"><thead><tr><th>RANK</th><th>STUDY</th><th>LANGUAGE</th><th>WHAT A READ OF THIS STUDY INFORMS MOST</th><th>SHARE OF REMAINING UNCERTAINTY</th><th/></tr></thead><tbody>
    {data.rows.map(r=><tr key={r.study_id} onClick={()=>openStudy(r.study_id)}><td><strong>{r.rank}</strong></td><td><button className="study-link" onClick={e=>{e.stopPropagation();openStudy(r.study_id)}}><span className="study-icon"><Layers size={15}/></span>{short(r.study_id)}</button></td>
     <td>{LANGUAGES[r.language]||r.language}</td><td>{r.informs.map(i=><span className="inform" key={i.finding}>{i.finding} <span className={'state '+i.state}>{i.state}</span> <small>{i.expert_reads_so_far} reads</small></span>)}</td>
     <td>{pct(r.share_of_remaining_uncertainty,1)}</td><td><ChevronRight size={16}/></td></tr>)}</tbody></table></div>
   <p className="panel-note">{loading?'Updating… ':''}First {data.rows.length} of {data.budget} planned reads. The plan never looks at an image score or an expert label, so the trust values stay unbiased.</p>
  </section>
  {data.experiment&&<section className="panel"><div className="section-title"><div><h2>Does the plan beat random reads?</h2><p>Tested where the truth is known for every study, and replayed on the real expert studies.</p></div><span className="tag">EXPLORATORY</span></div>
   <div className="table-wrap"><table><thead><tr><th>OMISSION SHIFT</th><th>EXPERT READS</th><th>ERROR OF TRUST VALUES · PLANNED</th><th>RANDOM</th><th>DRAWS WHERE PLAN IS BETTER</th><th>WEIGHTED BY USE · PLANNED</th><th>RANDOM</th><th>DRAWS WHERE PLAN IS BETTER</th></tr></thead><tbody>
    {data.experiment.simulation.cells.map(c=><tr key={c.omission_shift+'-'+c.expert_reads}><td>{c.omission_shift}</td><td><strong>{c.expert_reads}</strong></td><td>{c.planned.error.mean.toFixed(3)}</td><td>{c.random.error.mean.toFixed(3)}</td><td>{pct(c.share_of_draws_planned_lower_error)}</td>
     <td>{c.planned.weighted_error.mean.toFixed(3)}</td><td>{c.random.weighted_error.mean.toFixed(3)}</td><td>{pct(c.share_of_draws_planned_lower_weighted_error)}</td></tr>)}</tbody></table></div>
   <p className="panel-note">Known-truth simulation on all {data.candidates+data.expert_studies} studies, {data.experiment.simulation.cells[0]?.draws} draws per row. {data.experiment.simulation.note} At 58 reads the plan and random reads are about equal; the plan pulls ahead as the budget grows.
    On the real expert studies ({data.experiment.replay.chosen} reads chosen from {data.experiment.replay.pool}, scored on the other {data.experiment.replay.test}, {data.experiment.replay.splits} splits) there is no difference: Brier score {data.experiment.replay.brier.planned.toFixed(3)} planned against {data.experiment.replay.brier.random.toFixed(3)} random,
    and the plan was better in {pct(data.experiment.replay.brier.share_of_splits_planned_lower)} of splits. {data.experiment.note}</p></section>}
 </>;
}

/* ---------- Review band ---------- */
type Outcome={decided_share:number;error:number|null;decided_share_interval?:number[]|null;error_interval?:number[]|null;miss_rate_when_called_absent:number|null;false_rate_when_called_present:number|null};
type Band={lower:number|null;upper:number|null};
type BandStudy={expert_studies:number;fixed:Outcome&Band;comparison:{target_error:number;one_band:Outcome;band_per_finding:Outcome}[];note:string;
 curves:Record<'symmetric_fixed'|'one_band'|'band_per_finding',{decided_share:number;error:number|null}[]>;
 bands:{target_error:number;one_band:Band;per_finding:(Band&{finding:string;decided_share:number;expert_cases:number})[]}[]};
const edge=(v:number|null)=>v==null?'not set':pct(v);
const line=(rows:{decided_share:number;error:number|null}[])=>rows.filter(r=>r.error!=null&&r.decided_share>0).map(r=>({x:r.decided_share,y:r.error as number})).sort((a,b)=>a.x-b.x);

function ReviewBand(){
 const {data,error}=useSaved<BandStudy>('/review-band'),[target,setTarget]=useState(0.10);
 if(!data)return <Unavailable name="The review band" error={error}/>;
 const chosen=data.bands.find(b=>Math.abs(b.target_error-target)<1e-9)||data.bands[0],declared=data.comparison.find(c=>Math.abs(c.target_error-target)<1e-9);
 return <>
  <div className="stats validation-stats">
   <div className="stat"><div className="stat-top">Band for a {pct(target)} target<SlidersHorizontal size={17}/></div><strong>{edge(chosen.one_band.lower)} – {edge(chosen.one_band.upper)}</strong><small>One band for all findings, set on {data.expert_studies} expert-read studies</small></div>
   <div className="stat"><div className="stat-top">Fixed band 20% – 80%<Gauge size={17}/></div><strong>{pct(data.fixed.error,1)} wrong</strong><small>Decides {pct(data.fixed.decided_share)} of findings · interval {span(data.fixed.error_interval)}</small></div>
   <div className="stat"><div className="stat-top">Data-driven, one band<Gauge size={17}/></div><strong>{declared?pct(declared.one_band.error,1)+' wrong':'—'}</strong><small>{declared?`Decides ${pct(declared.one_band.decided_share)} · interval ${span(declared.one_band.error_interval)}`:'Checked at 5%, 10%, 15% and 20%'}</small></div>
   <div className="stat"><div className="stat-top">Data-driven, per finding<Gauge size={17}/></div><strong>{declared?pct(declared.band_per_finding.error,1)+' wrong':'—'}</strong><small>{declared?`Decides ${pct(declared.band_per_finding.decided_share)} · interval ${span(declared.band_per_finding.error_interval)}`:'Checked at 5%, 10%, 15% and 20%'}</small></div>
  </div>
  <section className="panel">
   <div className="section-title"><div><h2>Review band from a target error</h2><p>Below the band a finding is called absent, above it present, inside it goes to a person. Choose how many wrong calls you accept.</p></div>
    <label className="range-row">Target error<input type="range" min={0.02} max={0.30} step={0.01} value={target} onChange={e=>setTarget(Number(e.target.value))}/><strong>{pct(target)}</strong></label></div>
   <div className="validation-grid tool-grid"><div>
    <LineChart title="Wrong calls against the share of findings decided without review" xLabel="Share of findings decided without review" yLabel="Wrong among decided" xTicks={[0,0.25,0.5,0.75,1]} yTicks={[0,0.1,0.2,0.3]} formatX={v=>pct(v)} formatY={v=>pct(v)}
     series={[{key:'fixed',name:'Fixed bands',points:line(data.curves.symmetric_fixed)},{key:'one',name:'One band',points:line(data.curves.one_band)},{key:'per',name:'Per finding',points:line(data.curves.band_per_finding)}]}/>
    <p className="panel-note">Lower is better at the same share decided. “Fixed bands” are bands of the form c to 100% − c, of which 20% – 80% is one. The data-driven curves are measured on studies that did not set the band.</p></div>
    <div className="table-wrap"><table className="compact-table"><thead><tr><th>FINDING</th><th>CALL ABSENT BELOW</th><th>CALL PRESENT ABOVE</th><th>DECIDED</th></tr></thead><tbody>
     {chosen.per_finding.map(f=><tr key={f.finding}><td><strong>{f.finding}</strong></td><td>{edge(f.lower)}</td><td>{edge(f.upper)}</td><td>{pct(f.decided_share)}</td></tr>)}</tbody></table></div></div>
   <div className="table-wrap"><table><thead><tr><th>TARGET ERROR</th><th>ONE BAND · DECIDED</th><th>WRONG · 95% INTERVAL</th><th>PER FINDING · DECIDED</th><th>WRONG · 95% INTERVAL</th></tr></thead><tbody>
    <tr><td><strong>Fixed 20% – 80%</strong></td><td>{pct(data.fixed.decided_share)}</td><td>{pct(data.fixed.error,1)} · {span(data.fixed.error_interval)}</td><td>—</td><td>—</td></tr>
    {data.comparison.map(c=><tr key={c.target_error} className={c===declared?'proposed-row':''}><td><strong>{pct(c.target_error)}</strong></td><td>{pct(c.one_band.decided_share)}</td><td>{pct(c.one_band.error,1)} · {span(c.one_band.error_interval)}</td>
     <td>{pct(c.band_per_finding.decided_share)}</td><td>{pct(c.band_per_finding.error,1)} · {span(c.band_per_finding.error_interval)}</td></tr>)}</tbody></table></div>
   <p className="panel-note"><strong>Result: the data-driven band does not keep its promise yet.</strong> On held-out studies a band per finding makes about twice as many wrong calls as its target, and one shared band is close to its target only from 10% upward. With {data.expert_studies} expert studies there are too few cases to set a band per finding. The fixed band stays the policy used in the Clinical screen. {data.note}</p>
  </section>
 </>;
}

/* ---------- Site calibration ---------- */
type Range={mean:number;low:number;high:number};
type Check={dataset:string;finding:string;outcome:string;volumes:number;exams:number;target_specificity:number;at_half:{specificity:number;sensitivity:number};note:string;
 rows:{labelled_exams:number;draws:number;threshold:Range;specificity:Range;sensitivity:Range;share_of_draws_within_five_points:number}[]};
type Calibration={target_specificity:number;threshold:number;threshold_interval:number[]|null;scans:number;positives:number;negatives:number;warnings:string[];note:string;
 on_these_scans:{sensitivity:number|null;specificity:number|null}};

export function SiteCalibration(){
 const [target,setTarget]=useState(0.9),{data,error}=useSaved<Check>(`/site-calibration?target=${target}`);
 const [text,setText]=useState(''),[own,setOwn]=useState<Calibration|null>(null),[problem,setProblem]=useState('');
 async function calibrate(){
  const rows=text.split(/\n/).map(l=>l.trim()).filter(Boolean).map(l=>l.split(/[,;\t ]+/).map(Number));
  if(rows.length<2||rows.some(r=>r.length<2||r.slice(0,2).some(v=>!Number.isFinite(v)))){setProblem('Each line needs a score between 0 and 1 and a label of 0 or 1, for example: 0.31, 1');setOwn(null);return}
  try{setOwn(await getJSON<Calibration>('/site-calibration',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({scores:rows.map(r=>r[0]),labels:rows.map(r=>r[1]),target})}));setProblem('')}
  catch(e){setProblem((e as Error).message);setOwn(null)}
 }
 async function example(){try{const d=await getJSON<{rows:{score:number;label:number}[]}>('/site-calibration/example?exams=40');setText(d.rows.map(r=>`${r.score}, ${r.label}`).join('\n'));setOwn(null);setProblem('')}catch(e){setProblem((e as Error).message)}}
 if(!data)return <Unavailable name="Site calibration" error={error}/>;
 const forty=data.rows.find(r=>r.labelled_exams===40)||data.rows[0],sizes=data.rows.map(r=>r.labelled_exams);
 return <>
  <div className="stats validation-stats">
   <div className="stat"><div className="stat-top">Without calibration<Gauge size={17}/></div><strong>{pct(data.at_half.sensitivity)} found</strong><small>At the usual 50% threshold on {data.dataset}: specificity {pct(data.at_half.specificity)}</small></div>
   <div className="stat"><div className="stat-top">Threshold from {forty.labelled_exams} local scans<SlidersHorizontal size={17}/></div><strong>{pct(forty.threshold.mean)}</strong><small>Between {pct(forty.threshold.low)} and {pct(forty.threshold.high)} depending on which scans were labelled</small></div>
   <div className="stat"><div className="stat-top">Specificity reached<Gauge size={17}/></div><strong>{pct(forty.specificity.mean)}</strong><small>Target {pct(data.target_specificity)} · between {pct(forty.specificity.low)} and {pct(forty.specificity.high)}</small></div>
   <div className="stat"><div className="stat-top">Injuries found at that threshold<Gauge size={17}/></div><strong>{pct(forty.sensitivity.mean)}</strong><small>Between {pct(forty.sensitivity.low)} and {pct(forty.sensitivity.high)}</small></div>
  </div>
  <section className="panel">
   <div className="section-title"><div><h2>How many local scans does a new site need?</h2><p>{data.finding} on {data.dataset} ({data.exams} exams from another hospital). The threshold is set on a few labelled exams and measured on all the others.</p></div>
    <label className="inline-select">Target specificity<select value={target} onChange={e=>setTarget(Number(e.target.value))}>{[0.8,0.85,0.9,0.95].map(t=><option key={t} value={t}>{pct(t)}</option>)}</select></label></div>
   <div className="validation-grid tool-grid"><div>
    <LineChart title="Specificity reached on other exams against the number of labelled exams" xLabel="Labelled local exams" yLabel="Specificity on the other exams" xTicks={sizes} yTicks={[0.5,0.6,0.7,0.8,0.9,1]} logX snap formatY={v=>pct(v)}
     series={[{key:'high',name:'Best 2.5% of draws',points:data.rows.map(r=>({x:r.labelled_exams,y:r.specificity.high}))},{key:'mean',name:'Average',points:data.rows.map(r=>({x:r.labelled_exams,y:r.specificity.mean}))},{key:'low',name:'Worst 2.5% of draws',points:data.rows.map(r=>({x:r.labelled_exams,y:r.specificity.low}))}]}/>
    <p className="panel-note">{data.note}</p></div>
    <div className="table-wrap"><table className="compact-table"><thead><tr><th>LABELLED EXAMS</th><th>THRESHOLD</th><th>SPECIFICITY REACHED</th><th>WITHIN 5 POINTS OF TARGET</th></tr></thead><tbody>
     {data.rows.map(r=><tr key={r.labelled_exams}><td><strong>{r.labelled_exams}</strong></td><td>{pct(r.threshold.mean)} · {pct(r.threshold.low)} to {pct(r.threshold.high)}</td><td>{pct(r.specificity.mean)} · {pct(r.specificity.low)} to {pct(r.specificity.high)}</td><td>{pct(r.share_of_draws_within_five_points)} of draws</td></tr>)}</tbody></table></div></div>
  </section>
  <section className="panel">
   <div className="section-title"><div><h2>Calibrate on your own scans</h2><p>One line per scan: the model score for the finding, then 1 if the finding is truly present or 0 if not.</p></div><span className="tool-actions"><button className="button secondary" onClick={example}>Load 40 example exams</button><button className="button" onClick={calibrate} disabled={!text.trim()}>Set threshold</button></span></div>
   <div className="assistant-body"><textarea className="report-input small" value={text} onChange={e=>setText(e.target.value)} placeholder={'0.31, 1\n0.08, 0\n0.12, 0\n0.44, 1'} spellCheck={false} aria-label="Scores and labels"/>
    {problem&&<div className="alert">{problem}</div>}
    {own&&<><div className="prompt-card clear"><SlidersHorizontal size={18}/><div><strong>Call the finding present above {pct(own.threshold,1)}</strong>
      <small>For {pct(own.target_specificity)} specificity on {own.scans} scans ({own.positives} with the finding, {own.negatives} without). The threshold could lie between {own.threshold_interval?`${pct(own.threshold_interval[0],1)} and ${pct(own.threshold_interval[1],1)}`:'—'}.
       On these scans it finds {pct(own.on_these_scans.sensitivity)} of the true cases.</small></div></div>
     {own.warnings.map(w=><div className="alert" key={w}>{w}</div>)}<p className="panel-note">{own.note}</p></>}
   </div>
  </section>
 </>;
}

const TOOLS=[{key:'planner',name:'Read planner'},{key:'band',name:'Review band'},{key:'site',name:'Site calibration'}];
export function DecisionTools({openStudy}:{openStudy:(id:string)=>void}){
 const [tool,setTool]=useState('planner');
 return <>
  <div className="validation-bar"><div className="segmented">{TOOLS.map(t=><button key={t.key} className={t.key===tool?'selected':''} onClick={()=>setTool(t.key)}>{t.name}</button>)}</div><span className="status">Research tools · not validated for clinical use</span></div>
  {tool==='planner'&&<ReadPlanner openStudy={openStudy}/>}{tool==='band'&&<ReviewBand/>}{tool==='site'&&<SiteCalibration/>}
 </>;
}
