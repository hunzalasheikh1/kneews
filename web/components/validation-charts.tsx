'use client';
import {useRef,useState} from 'react';

// Categorical slots in fixed order (validated together for colour-vision separation on a white surface).
export const SERIES_COLORS=['#257de0','#f47230','#00b894'];
export type ChartSeries={key:string;name:string;points:{x:number;y:number}[]};
type Props={series:ChartSeries[];xLabel:string;yLabel:string;xTicks:number[];yTicks:number[];logX?:boolean;snap?:boolean;diagonal?:boolean;
 formatX?:(x:number)=>string;formatY?:(y:number)=>string;describeX?:(x:number)=>string;title:string};

const W=600,H=300,LEFT=48,RIGHT=132,TOP=12,BOTTOM=42;

function valueAt(points:{x:number;y:number}[],x:number){
 if(!points.length)return null;
 if(x<=points[0].x)return points[0].y;
 for(let i=1;i<points.length;i++){const a=points[i-1],b=points[i];if(x<=b.x)return b.x===a.x?Math.max(a.y,b.y):a.y+(b.y-a.y)*(x-a.x)/(b.x-a.x)}
 return points[points.length-1].y;
}

/** Line chart with a legend, direct end labels and a crosshair readout of every series. */
export function LineChart({series,xLabel,yLabel,xTicks,yTicks,logX,snap,diagonal,formatX=String,formatY=v=>v.toFixed(2),describeX,title}:Props){
 const [hover,setHover]=useState<number|null>(null),frame=useRef<HTMLDivElement>(null);
 const tx=(v:number)=>logX?Math.log(v):v;
 const x0=tx(xTicks[0]),x1=tx(xTicks[xTicks.length-1]),y0=yTicks[0],y1=yTicks[yTicks.length-1];
 const px=(v:number)=>LEFT+(tx(v)-x0)/(x1-x0)*(W-LEFT-RIGHT),py=(v:number)=>H-BOTTOM-(v-y0)/(y1-y0)*(H-TOP-BOTTOM);
 function move(event:React.PointerEvent<SVGRectElement>){
  const box=event.currentTarget.getBoundingClientRect(),share=Math.min(1,Math.max(0,(event.clientX-box.left)/box.width));
  const raw=x0+share*(x1-x0),value=logX?Math.exp(raw):raw;
  setHover(snap?xTicks.reduce((best,t)=>Math.abs(tx(t)-raw)<Math.abs(tx(best)-raw)?t:best,xTicks[0]):value);
 }
 // Keep end labels at least 14px apart so close lines stay readable.
 const ends=series.map((s,i)=>({i,name:s.name,y:py(s.points[s.points.length-1].y)})).sort((a,b)=>a.y-b.y);
 for(let i=1;i<ends.length;i++)if(ends[i].y-ends[i-1].y<14)ends[i].y=ends[i-1].y+14;
 return <figure className="chart" ref={frame}>
  <div className="chart-legend">{series.map((s,i)=><span key={s.key}><i style={{background:SERIES_COLORS[i]}}/>{s.name}</span>)}</div>
  <div className="chart-frame">
   <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title}>
    {yTicks.map(t=><g key={t}><line x1={LEFT} x2={W-RIGHT} y1={py(t)} y2={py(t)} className="chart-grid"/><text x={LEFT-8} y={py(t)+3} textAnchor="end" className="chart-tick">{formatY(t)}</text></g>)}
    {xTicks.map(t=><text key={t} x={px(t)} y={H-BOTTOM+16} textAnchor="middle" className="chart-tick">{formatX(t)}</text>)}
    <text x={(LEFT+W-RIGHT)/2} y={H-6} textAnchor="middle" className="chart-axis">{xLabel}</text>
    <text transform={`translate(12 ${(TOP+H-BOTTOM)/2}) rotate(-90)`} textAnchor="middle" className="chart-axis">{yLabel}</text>
    {diagonal&&<line x1={px(xTicks[0])} y1={py(y0)} x2={px(xTicks[xTicks.length-1])} y2={py(y1)} className="chart-reference"/>}
    {series.map((s,i)=><g key={s.key}><polyline fill="none" stroke={SERIES_COLORS[i]} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" points={s.points.map(p=>`${px(p.x)},${py(p.y)}`).join(' ')}/>
     {snap&&s.points.map(p=><circle key={p.x} cx={px(p.x)} cy={py(p.y)} r={4} fill={SERIES_COLORS[i]} stroke="#fff" strokeWidth={2}/>)}</g>)}
    {ends.map(e=><g key={e.i}><line x1={W-RIGHT+6} x2={W-RIGHT+18} y1={e.y} y2={e.y} stroke={SERIES_COLORS[e.i]} strokeWidth={2}/><text x={W-RIGHT+23} y={e.y+3} className="chart-label">{e.name}</text></g>)}
    {hover!=null&&<><line x1={px(hover)} x2={px(hover)} y1={TOP} y2={H-BOTTOM} className="chart-cross"/>
     {series.map((s,i)=>{const v=valueAt(s.points,hover);return v==null?null:<circle key={s.key} cx={px(hover)} cy={py(v)} r={4.5} fill={SERIES_COLORS[i]} stroke="#fff" strokeWidth={2}/>})}</>}
    <rect x={LEFT} y={TOP} width={W-LEFT-RIGHT} height={H-TOP-BOTTOM} fill="transparent" onPointerMove={move} onPointerLeave={()=>setHover(null)}/>
   </svg>
   {hover!=null&&<div className="chart-tip" style={{left:`${Math.min(72,px(hover)/W*100+2)}%`}}>
    <small>{describeX?describeX(hover):`${xLabel}: ${formatX(hover)}`}</small>
    {series.map((s,i)=>{const v=valueAt(s.points,hover);return <div key={s.key}><i style={{background:SERIES_COLORS[i]}}/><strong>{v==null?'—':formatY(v)}</strong><span>{s.name}</span></div>})}
   </div>}
  </div>
 </figure>;
}

/** Table cell shaded on one hue by value; the number stays in the text colour. */
export function HeatCell({value,low=0.5,high=0.9,best}:{value:number|null|undefined;low?:number;high?:number;best?:boolean}){
 if(value==null)return <td className="heat">—</td>;
 const share=Math.min(1,Math.max(0,(value-low)/(high-low)));
 return <td className={'heat'+(best?' best':'')} style={{background:`rgba(37,125,224,${(0.04+share*0.38).toFixed(3)})`}} title={value.toFixed(3)}>{value.toFixed(2)}</td>;
}
