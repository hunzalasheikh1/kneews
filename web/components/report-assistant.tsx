'use client';
import {useEffect,useRef,useState} from 'react';
import {BellRing,CheckCircle2,ChevronRight,FileText,Layers,ScanSearch} from 'lucide-react';
import {getJSON} from '../lib/api';

type FindingRow={finding:string;state:string;evidence:string[];image_share_scored_lower:number};
type Prompt={finding:string;image_share_scored_lower:number};
type Floor={floor:number;prompts:number;truly_present:number;share_truly_present:number|null;chance:number;share_of_missed_findings_prompted:number|null;missed_findings:number;
 prompts_per_study:number;studies_with_a_prompt:number;minus_chance_interval:number[]|null};
type Replay={expert_studies:number;studies_ranked:number;default_floor:number;floors:Floor[];note:string};
type Result={study_id:string;expert_read:boolean;language:string;reader:string;floor:number;findings:FindingRow[];prompts:Prompt[];replay:Replay|null;note:string};
type Example={study_id:string;finding:string};
const READERS:Record<string,string>={stored:'Stored reading by the local language model',rules:'Read by the rule labeller as you type',local_llm:'Read by the local language model'};
const pct=(n:number,digits=0)=>(n*100).toFixed(digits)+'%';
const short=(id:string)=>id.slice(-14);
/** A rank is never shown as 100%: the top study is still only above the others. */
const rank=(n:number)=>n>=0.99?pct(Math.min(n,0.999),1):pct(n);
const signed=(n:number)=>(n<0?'−':'+')+pct(Math.abs(n));
const SAMPLES=[
 {name:'Short report',text:'Complete tear of the anterior cruciate ligament. Medial meniscus intact. No joint effusion.'},
 {name:'Fuller report',text:'Complete tear of the anterior cruciate ligament. Medial collateral ligament intact. Horizontal tear of the posterior horn of the medial meniscus. Lateral meniscus intact. Moderate joint effusion. Bone contusion of the lateral femoral condyle. No fracture. No Baker\'s cyst.'},
 {name:'Spanish report',text:'Rotura completa del ligamento cruzado anterior. Menisco medial sin alteraciones. Derrame articular moderado. Sin fractura.'}];
const post=(body:object)=>getJSON<Result>('/report-assistant',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});

export function ReportAssistant({openStudy}:{openStudy:(id:string)=>void}){
 const [examples,setExamples]=useState<Example[]>([]),[study,setStudy]=useState(''),[entry,setEntry]=useState(''),[report,setReport]=useState(''),[edited,setEdited]=useState(false);
 const [floor,setFloor]=useState(0.9),[result,setResult]=useState<Result|null>(null),[error,setError]=useState(''),[busy,setBusy]=useState(false),[slow,setSlow]=useState(false);
 const request=useRef(0);
 useEffect(()=>{getJSON<{rows:Example[]}>('/second-look?kind=omitted&limit=40&checked_only=true').then(d=>{
   const seen=new Set<string>(),picked=d.rows.filter(r=>!seen.has(r.study_id)&&seen.add(r.study_id)).slice(0,6);setExamples(picked);if(picked[0])load(picked[0].study_id)}).catch(e=>setError((e as Error).message))},[]);
 async function load(id:string){
  setBusy(true);setError('');
  try{const detail=await getJSON<{id:string;report:string}>('/studies/'+encodeURIComponent(id));setStudy(detail.id);setEntry(detail.id);setReport(detail.report||'');setEdited(false)}
  catch(e){setError((e as Error).message)}finally{setBusy(false)}
 }
 // Stored states until the text is edited; afterwards the rule labeller re-reads the text shortly after each keystroke.
 useEffect(()=>{if(!study)return;const id=++request.current;
  const timer=setTimeout(()=>{post(edited?{study_id:study,report,floor}:{study_id:study,floor}).then(r=>{if(id===request.current){setResult(r);setError('')}}).catch(e=>{if(id===request.current)setError((e as Error).message)})},edited?350:0);
  return()=>clearTimeout(timer)},[study,report,edited,floor]);
 async function readWithModel(){
  const id=++request.current;setSlow(true);
  try{const r=await post({study_id:study,report,floor,use_local_model:true});if(id===request.current){setResult(r);setError('')}}
  catch(e){setError((e as Error).message)}finally{setSlow(false)}
 }
 const replay=result?.replay,row=replay?.floors.find(f=>Math.abs(f.floor-floor)<1e-9);
 return <>
  {row&&<div className="stats validation-stats">
   <div className="stat"><div className="stat-top">Prompts that were truly missed findings<BellRing size={17}/></div><strong>{row.share_truly_present==null?'—':pct(row.share_truly_present)}</strong><small>{row.truly_present} of {row.prompts} prompts on the {replay!.expert_studies} expert-read studies</small></div>
   <div className="stat"><div className="stat-top">By chance<ScanSearch size={17}/></div><strong>{pct(row.chance)}</strong><small>Share of all unmentioned findings that experts found present</small></div>
   <div className="stat"><div className="stat-top">Missed findings caught<CheckCircle2 size={17}/></div><strong>{row.share_of_missed_findings_prompted==null?'—':pct(row.share_of_missed_findings_prompted)}</strong><small>{row.truly_present} of the {row.missed_findings} findings the reports left out</small></div>
   <div className="stat"><div className="stat-top">Prompts per report<Layers size={17}/></div><strong>{row.prompts_per_study.toFixed(2)}</strong><small>{row.studies_with_a_prompt} of {replay!.expert_studies} reports got at least one</small></div>
  </div>}
  <div className="assistant-grid">
   <section className="panel">
    <div className="section-title"><div><h2>Report</h2><p>Open a study, then edit or paste its report. The reading updates as you type.</p></div>
     <label className="inline-select">Prompt when images rank above<select value={floor} onChange={e=>setFloor(Number(e.target.value))}><option value={0.8}>80% of studies</option><option value={0.9}>90% of studies</option><option value={0.95}>95% of studies</option></select></label></div>
    <div className="assistant-body">
     <form className="assistant-study" onSubmit={e=>{e.preventDefault();if(entry.trim())load(entry.trim())}}>
      <input value={entry} onChange={e=>setEntry(e.target.value)} placeholder="Study ID" aria-label="Study ID"/><button className="button secondary" disabled={busy}>Open</button></form>
     {examples.length>0&&<div className="chip-row"><span>Example studies</span>{examples.map(x=><button key={x.study_id} className={x.study_id===study?'chip selected':'chip'} onClick={()=>load(x.study_id)}>…{short(x.study_id)}</button>)}</div>}
     <div className="chip-row"><span>Example reports</span>{SAMPLES.map(s=><button key={s.name} className={report===s.text?'chip selected':'chip'} disabled={!study} onClick={()=>{setReport(s.text);setEdited(true)}}>{s.name}</button>)}</div>
     <textarea className="report-input" value={report} onChange={e=>{setReport(e.target.value);setEdited(true)}} placeholder="Paste or write the report here" spellCheck={false} aria-label="Report text"/>
     <div className="assistant-actions"><span className="tag">{result?READERS[result.reader]||result.reader:'—'}</span>
      <span><button className="text-button" disabled={!edited||busy} onClick={()=>load(study)}>Restore stored report</button>
      <button className="button secondary" disabled={!study||!report.trim()||slow} onClick={readWithModel}>{slow?'Reading… this can take a minute':'Read with local model'}</button></span></div>
     {error&&<div className="alert">{error}</div>}
    </div>
   </section>
   <section className="panel">
    <div className="section-title"><div><h2>Check before signing</h2><p>Findings this report does not mention although the images rank them high.</p></div>{result&&<button className="button secondary" onClick={()=>openStudy(result.study_id)}><FileText size={15}/> Open images</button>}</div>
    <div className="assistant-body">
     {!result&&<div className="empty"><p>{error?'No reading available.':'Loading…'}</p></div>}
     {result&&result.prompts.length===0&&<div className="prompt-card clear"><CheckCircle2 size={18}/><div><strong>No prompt for this report</strong><small>No unmentioned finding is ranked above {pct(result.floor)} of studies by the image model.</small></div></div>}
     {result?.prompts.map(p=><div className="prompt-card" key={p.finding}><BellRing size={18}/><div><strong>{p.finding} is not mentioned</strong>
       <small>The image model scores it higher than {rank(p.image_share_scored_lower)} of all {replay?.studies_ranked.toLocaleString()||''} studies. Check the images and add a sentence if it is there or if it is not.</small></div></div>)}
     {result&&<div className="table-wrap"><table className="compact-table"><thead><tr><th>FINDING</th><th>REPORT SAYS</th><th>IMAGE RANK</th><th>SENTENCE</th></tr></thead><tbody>
      {result.findings.map(f=><tr key={f.finding} className={result.prompts.some(p=>p.finding===f.finding)?'proposed-row':''}><td><strong>{f.finding}</strong></td><td><span className={'state '+f.state}>{f.state}</span></td>
       <td>higher than {rank(f.image_share_scored_lower)}</td><td className="evidence-cell">{f.evidence[0]||'—'}</td></tr>)}</tbody></table></div>}
     {result&&<p className="panel-note">{result.expert_read?'This study is one of the expert-read studies. ':''}{result.note}</p>}
    </div>
   </section>
  </div>
  {replay&&<section className="panel"><div className="section-title"><div><h2>How often is a prompt right?</h2><p>The same rule replayed on the {replay.expert_studies} expert-read studies, where the true findings are known.</p></div><span className="tag">EXPERT-READ STUDIES ONLY</span></div>
   <div className="table-wrap"><table><thead><tr><th>PROMPT WHEN IMAGES RANK ABOVE</th><th>PROMPTS</th><th>TRULY PRESENT</th><th>SHARE RIGHT</th><th>BY CHANCE</th><th>GAIN OVER CHANCE · 95% INTERVAL</th><th>MISSED FINDINGS CAUGHT</th></tr></thead><tbody>
    {replay.floors.map(f=><tr key={f.floor} className={Math.abs(f.floor-floor)<1e-9?'proposed-row':''}><td><strong>{pct(f.floor)} of studies</strong></td><td>{f.prompts}</td><td>{f.truly_present}</td><td>{f.share_truly_present==null?'—':pct(f.share_truly_present)}</td><td>{pct(f.chance)}</td>
     <td>{f.minus_chance_interval?`${signed(f.minus_chance_interval[0])} to ${signed(f.minus_chance_interval[1])}`:'—'}</td><td>{f.share_of_missed_findings_prompted==null?'—':`${pct(f.share_of_missed_findings_prompted)} · ${f.truly_present} of ${f.missed_findings}`}</td></tr>)}
   </tbody></table></div>
   <p className="panel-note">{replay.note} The direction of this result was already known from the Second look check before the replay was run. <button className="text-button" onClick={()=>openStudy(study)} disabled={!study}>Open this study <ChevronRight size={13}/></button></p></section>}
 </>;
}
