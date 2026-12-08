'use client';
import {useState} from 'react';
import {ArrowLeft,ArrowRight,BellRing,ListChecks,ScanSearch,SlidersHorizontal,Stethoscope} from 'lucide-react';
import {ClinicalWorkspace} from './clinical-workspace';
import {ReportAssistant} from './report-assistant';
import {SecondLook} from './second-look';
import {ReadPlanner,SiteCalibration} from './decision-tools';

type Step={key:string;title:string;icon:typeof Stethoscope;who:string;problem:string;how:string[];value:string;proof:string};
const STEPS:Step[]=[
 {key:'scan',title:'Read a scan',icon:Stethoscope,who:'Radiologist',
  problem:'Every knee MRI has 12 things to check. Under time pressure some are skipped.',
  how:['Open an example scan or upload your own.','Press Analyse.','Read the 12 findings. Press “Why” on a finding to see which image series led to it.'],
  value:'A second opinion on all 12 findings in about a minute, with a clear flag when the model is not sure.',
  proof:'The model was tested on 58 expert-read studies and on 917 scans from another hospital. Its probabilities are closer to the truth than the standard method (calibration error 0.12 against 0.15).'},
 {key:'report',title:'Write the report',icon:BellRing,who:'Radiologist',
  problem:'A report answers the question that was asked. Findings nobody asked about are often left out.',
  how:['Pick a study and type or paste the report.','The app reads each sentence as you type.','It reminds you of findings the report skips although the images rank them high.'],
  value:'A reminder before signing, so fewer findings are missed.',
  proof:'On expert-read studies 43% of the reminders pointed at a finding that was really there. A random reminder is right 14% of the time.'},
 {key:'look',title:'Check old reports',icon:ScanSearch,who:'Head of department',
  problem:'Thousands of signed reports may have missed something, and nobody has time to re-read them all.',
  how:['Open the list. The most suspicious reports are on top.','Filter by finding or by report language.','Open a study to see its report next to the images.'],
  value:'Re-read the 20 most suspicious reports instead of 4,000.',
  proof:'Of the top 20 flags, 11 were truly missed findings. Picking 20 at random gives 3. This held up for 5 of the 12 findings; the list shows which.'},
 {key:'site',title:'Set up at a new hospital',icon:SlidersHorizontal,who:'Hospital lead or IT',
  problem:'A model tuned on one hospital does not work unchanged on another. Scanners and patients differ.',
  how:['Label a small number of local scans.','Paste the scores and labels below.','The app gives the threshold to use at this hospital and how sure it is.'],
  value:'The model becomes usable at a new site with about 40 labelled scans instead of thousands.',
  proof:'At another hospital the unchanged model found 2% of ACL injuries. With a threshold set from 40 local scans it found 30% at 88% specificity.'},
 {key:'plan',title:'Plan expert reads',icon:ListChecks,who:'Research or quality team',
  problem:'Expert time is the scarcest resource. Which studies should the expert read to improve the system most?',
  how:['Choose how many reads you can afford.','The app lists the studies to read first.','The chart shows the expected gain against picking at random.'],
  value:'Each hour of expert time is spent where the system knows least.',
  proof:'Honest result: in simulation the plan beats random reads once there are a few hundred reads. On our 58 real expert studies there is no measurable gain yet.'}];

export function GuidedDemo({openStudy}:{openStudy:(id:string)=>void}){
 const [index,setIndex]=useState(0),step=STEPS[index],Icon=step.icon;
 return <>
  <ol className="demo-steps">{STEPS.map((s,i)=><li key={s.key}><button className={i===index?'current':i<index?'done':''} onClick={()=>setIndex(i)}><span>{i+1}</span>{s.title}</button></li>)}</ol>
  <section className="panel demo-card">
   <div className="demo-head"><span className="demo-icon"><Icon size={22}/></span><div><small>STEP {index+1} OF {STEPS.length} · FOR THE {step.who.toUpperCase()}</small><h2>{step.title}</h2></div>
    <div className="demo-nav"><button className="button secondary" disabled={index===0} onClick={()=>setIndex(index-1)}><ArrowLeft size={15}/> Back</button>
     <button className="button" disabled={index===STEPS.length-1} onClick={()=>setIndex(index+1)}>Next <ArrowRight size={15}/></button></div></div>
   <div className="demo-grid">
    <div><h4>The problem</h4><p>{step.problem}</p></div>
    <div><h4>What you do</h4><ol>{step.how.map(h=><li key={h}>{h}</li>)}</ol></div>
    <div><h4>What you get</h4><p>{step.value}</p></div>
    <div><h4>How we know</h4><p>{step.proof}</p></div>
   </div>
  </section>
  <div className="demo-try">TRY IT BELOW</div>
  {step.key==='scan'&&<ClinicalWorkspace/>}
  {step.key==='report'&&<ReportAssistant openStudy={openStudy}/>}
  {step.key==='look'&&<SecondLook openStudy={openStudy}/>}
  {step.key==='site'&&<SiteCalibration/>}
  {step.key==='plan'&&<ReadPlanner openStudy={openStudy}/>}
  <p className="demo-foot">KneeWS is a research and decision-support tool. It is not a medical device and has not been validated for use on patients.</p>
 </>;
}
