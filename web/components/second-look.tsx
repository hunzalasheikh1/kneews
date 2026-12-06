'use client';
import {useEffect,useState} from 'react';
import {ChevronRight,Layers,ScanSearch} from 'lucide-react';
import {getJSON} from '../lib/api';

type Row={rank:number;image_share_scored_lower:number;study_id:string;finding:string;report_state:string;language:string;site:string;probability_present:number;image_probability:number;report_trust:number;
 registered_target:number;other_findings_mentioned:number;site_mention_share:number;site_studies:number};
type Stratum={concordance:number|null;pairs:number;interval:number[]|null};
type Check={finding:string;expert_cells:number;true_cases:number;concordance:number|null;pairs:number;report_only_cells:number;verdict:string};
type Worklist={kind:string;description:string;eligible_cells:number;rows:Row[];findings:string[];languages:string[];note:string;finding_check:Check[]|null;held_up:string[];
 expert_check:{cells:number;positives:number;base_rate:number;top_hits:Record<string,Record<string,number>>;within_state_concordance:Stratum}};
const KINDS=[{key:'omitted',name:'Possibly missed by the report'},{key:'unconfirmed',name:'Stated, not supported by images'}];
const LANGUAGES:Record<string,string>={en:'English',es:'Spanish',tr:'Turkish',hr:'Croatian',el:'Greek',de:'German',bg:'Bulgarian',nl:'Dutch',fr:'French',la:'Latin',bs:'Bosnian'};
const short=(id:string)=>id.slice(-14);
const pct=(n:number)=>(n*100).toFixed(0)+'%';

const VERDICTS:Record<string,{text:string;tone:string}>={held_up:{text:'Held up',tone:'better'},weak:{text:'Weak',tone:''},not_held:{text:'Did not hold up',tone:'worse'},too_few:{text:'Too few cases',tone:''},not_checked:{text:'Not checked',tone:'worse'}};
/** How far the flags of one finding could be checked on expert-read studies; the rule lives in the API. */
function evidence(c:Check|undefined){
 const v=VERDICTS[c?.verdict||'not_checked']||VERDICTS.not_checked;
 return {...v,detail:c?(c.concordance==null?`${c.expert_cells} expert cases, ${c.true_cases} true`:`${c.concordance.toFixed(2)} on ${c.pairs} pairs · ${c.true_cases} true of ${c.expert_cells}`):''};
}

export function SecondLook({openStudy}:{openStudy:(id:string)=>void}){
 const [kind,setKind]=useState('omitted'),[finding,setFinding]=useState('checked'),[language,setLanguage]=useState(''),[data,setData]=useState<Worklist|null>(null),[error,setError]=useState(''),[loading,setLoading]=useState(true);
 useEffect(()=>{let active=true;setLoading(true);
  getJSON<Worklist>(`/second-look?kind=${kind}&limit=30${finding==='checked'?'&checked_only=true':finding?`&finding=${encodeURIComponent(finding)}`:''}${language?`&language=${language}`:''}`)
   .then(d=>{if(active){setData(d);setError('')}}).catch(e=>{if(active)setError((e as Error).message)}).finally(()=>{if(active)setLoading(false)});
  return()=>{active=false}},[kind,finding,language]);
 if(error&&!data)return <section className="panel"><div className="empty"><ScanSearch size={30}/><h3>Second look is not available</h3><p>{error}</p></div></section>;
 if(!data)return <section className="panel"><div className="empty"><p>Loading the worklist…</p></div></section>;
 const check=data.expert_check,omitted=kind==='omitted',ours=check.top_hits.fused_style,baseline=check.top_hits.registered_target,strata=check.within_state_concordance;
 const checks=Object.fromEntries((data.finding_check||[]).map(c=>[c.finding,c]));
 return <>
  <div className="stats validation-stats">
   <div className="stat"><div className="stat-top">{omitted?'Unmentioned findings scored':'Stated findings scored'}<Layers size={17}/></div><strong>{data.eligible_cells.toLocaleString()}</strong><small>Report-only studies · every score from models that did not train on that study</small></div>
   <div className="stat"><div className="stat-top">{omitted?'Truly present when unmentioned':'Truly absent when stated'}<ScanSearch size={17}/></div><strong>{pct(check.base_rate)}</strong><small>{check.positives} of {check.cells} expert-read findings in this group</small></div>
   <div className="stat"><div className="stat-top">Hits in the top 20 · this ranking<ScanSearch size={17}/></div><strong>{ours['20'].toFixed(1)}</strong><small>Report target alone: {baseline['20'].toFixed(1)} · by chance: {(20*check.base_rate).toFixed(1)}</small></div>
   <div className="stat"><div className="stat-top">Ranking within this group<ScanSearch size={17}/></div><strong>{strata.concordance==null?'—':strata.concordance.toFixed(2)}</strong><small>{strata.interval?`95% interval ${strata.interval[0].toFixed(2)} to ${strata.interval[1].toFixed(2)} · `:''}0.50 is no information beyond the report</small></div>
  </div>
  <section className="panel">
   <div className="section-title"><div><h2>Second look</h2><p>{data.description}. Open a study to read its report next to the images.</p></div>
    <div className="segmented">{KINDS.map(k=><button key={k.key} className={k.key===kind?'selected':''} onClick={()=>setKind(k.key)}>{k.name}</button>)}</div></div>
   <div className="toolbar second-look-filters"><div className="filter-row">
     <label>Finding<select value={finding} onChange={e=>setFinding(e.target.value)}><option value="checked">Findings that held up on experts ({data.held_up.length})</option><option value="">All 12 findings, unchecked ones included</option>{data.findings.map(f=><option key={f}>{f}</option>)}</select></label>
     <label>Report language<select value={language} onChange={e=>setLanguage(e.target.value)}><option value="">All languages</option>{data.languages.map(l=><option key={l} value={l}>{LANGUAGES[l]||l}</option>)}</select></label>
    </div><span>{loading?'Updating…':`First ${data.rows.length} of ${data.eligible_cells.toLocaleString()}`}</span></div>
   <div className="table-wrap"><table className="compact-table"><thead><tr><th>RANK</th><th>STUDY</th><th>FINDING</th><th>CHECK ON EXPERTS</th><th>REPORT SAYS</th><th>LANGUAGE</th><th>IMAGE MODEL · AMONG ALL STUDIES</th><th>REPORT ALONE</th><th>OTHER FINDINGS MENTIONED</th><th>SITE MENTIONS THIS FINDING</th><th/></tr></thead>
    <tbody>{data.rows.map(r=><tr key={r.study_id+r.finding} onClick={()=>openStudy(r.study_id)}>
     <td><strong>{r.rank}</strong></td><td><button className="study-link" onClick={e=>{e.stopPropagation();openStudy(r.study_id)}}><span className="study-icon"><Layers size={15}/></span>{short(r.study_id)}</button></td>
     <td><strong>{r.finding}</strong></td><td><span className={`verdict ${evidence(checks[r.finding]).tone}`} title={evidence(checks[r.finding]).detail}>{evidence(checks[r.finding]).text}</span></td>
     <td><span className={'state '+r.report_state}>{r.report_state}</span></td><td>{LANGUAGES[r.language]||r.language}</td>
     <td title="Position of the image model's output for this finding among all studies">{omitted?`top ${Math.max(0.1,(1-r.image_share_scored_lower)*100).toFixed(1)}%`:`bottom ${Math.max(0.1,r.image_share_scored_lower*100).toFixed(1)}%`}</td><td>{pct(r.report_trust)} present</td>
     <td>{r.other_findings_mentioned} of 11</td><td title={`${r.site_studies} reports from this scanner group`}>in {pct(r.site_mention_share)} of reports</td><td><ChevronRight size={16}/></td></tr>)}</tbody></table>
    {!data.rows.length&&<div className="empty">No finding matches this selection.</div>}</div>
   <p className="panel-note">Ranked by the second-look score. The score is not shown as a number because it is over-confident: most of the first rows would read 100%. How to read a row: the score combines what the image model sees with what this report state usually means and how the report was written (how many other findings it mentions, how often this site mentions the finding). The list is ordered by the score. On the expert studies the image part is what finds the missed cases; reporting style alone does not. {data.note}</p>
  </section>
  {data.finding_check&&<section className="panel"><div className="section-title"><div><h2>How far each finding could be checked</h2><p>The same ranking on expert-read studies, one finding at a time. A flag for a finding marked “Not checked” has no expert evidence behind it.</p></div><span className="tag">EXPERT-READ STUDIES ONLY</span></div>
   <div className="table-wrap"><table><thead><tr><th>FINDING</th><th>{omitted?'UNMENTIONED IN REPORT-ONLY STUDIES':'STATED IN REPORT-ONLY STUDIES'}</th><th>EXPERT CASES IN THIS GROUP</th><th>{omitted?'TRULY PRESENT':'TRULY ABSENT'}</th><th>TRUE CASE RANKED ABOVE A NON-CASE</th><th>VERDICT</th></tr></thead><tbody>
    {data.finding_check.map(c=>{const e=evidence(c);return <tr key={c.finding}><td><strong>{c.finding}</strong></td><td>{c.report_only_cells.toLocaleString()}</td><td>{c.expert_cells}</td><td>{c.true_cases}</td><td>{c.concordance==null?'—':`${c.concordance.toFixed(2)} · ${c.pairs} pairs`}</td><td><span className={`verdict ${e.tone}`}>{e.text}</span></td></tr>})}
   </tbody></table></div>
   <p className="panel-note">A pair is one true case and one non-case of the same finding inside the same fold; 0.50 is chance. Verdicts are rough: “Held up” is 0.70 or more on at least ten pairs, “Did not hold up” is 0.55 or less, “Too few cases” is fewer than ten pairs. {omitted?'Reports almost always mention the ACL, the MCL and effusion, so the experts hold almost no unmentioned cases of them and flags for these three findings are unchecked.':'For most findings the model does not single out the stated findings that experts rejected; effusion is the exception.'}</p></section>}
 </>;
}
