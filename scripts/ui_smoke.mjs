import {chromium} from '../web/node_modules/playwright/index.mjs';
import {mkdir,writeFile} from 'node:fs/promises';
import assert from 'node:assert/strict';

const origin=process.env.KNEEWS_UI_URL||'http://127.0.0.1:3200';
const fixture=process.env.KNEEWS_UI_FIXTURE||'upload-55b45b3b-532c-44e2-a968-288e00f64bad';
const output=new URL('../artifacts/ui-qa/',import.meta.url);
await mkdir(output,{recursive:true});
let browser;
try{browser=await chromium.launch({channel:process.env.KNEEWS_UI_CHANNEL||'chrome',headless:true,timeout:20000});}
catch{browser=await chromium.launch({headless:true,timeout:20000});}
const page=await browser.newPage({viewport:{width:1440,height:1100}});
page.setDefaultTimeout(15000);
const errors=[];page.on('pageerror',error=>errors.push(error.message));
const checks=[];
async function check(name,run){await run();checks.push(name);console.log(JSON.stringify({check:name,status:'passed'}))}
try{
 const response=await page.request.get(`${origin}/api/studies/${fixture}`);
 assert.equal(response.status(),200);
 const study=await response.json();
 assert.equal(study.metadata.original_name,'synthetic-ui-fixture.nii.gz');
 assert.equal(study.split,'external');
 await page.goto(origin,{waitUntil:'domcontentloaded'});
 await check('Clinical workspace is the landing page with disclaimer and deployed model',async()=>{
  await page.getByRole('heading',{name:'Knee MRI assessment',level:1}).waitFor();
  await page.getByText(/not a medical device/).waitFor();
  await page.getByText('Deployed model',{exact:true}).waitFor();
  await page.locator('.case-item').first().waitFor();
 });
 await page.getByRole('button',{name:'Overview',exact:true}).click();
 await check('Overview loads real aggregate counts',async()=>{
  await page.getByText('Studies imported',{exact:true}).waitFor();
  await page.getByText('100.0%',{exact:true}).waitFor();
  await page.locator('table tbody tr').first().waitFor();
  await page.waitForFunction(()=>{const bar=document.querySelector('.dataset-panel .progress');return bar&&Math.abs(bar.getBoundingClientRect().width-bar.firstElementChild.getBoundingClientRect().width)<1});
 });
 await page.screenshot({path:new URL('overview-desktop.png',output).pathname,fullPage:true});
 for(const name of ['Pipeline','Experiments','Reliability','Label review']){
  await check(`${name} navigation`,async()=>{
   await page.getByRole('button',{name,exact:true}).click();
   await page.getByRole('heading',{name,exact:true,level:1}).waitFor();
  });
 }
 await page.getByRole('button',{name:'Study explorer',exact:true}).click();
 await page.getByRole('textbox',{name:'Search study ID'}).fill(fixture);
 await page.getByRole('button',{name:fixture.slice(-14),exact:true}).click();
 await check('Only synthetic fixture opened',async()=>{
  await page.getByText(/Synthetic display fixture; excluded from research/).waitFor();
  await page.getByRole('heading',{name:'Uploaded-study predictions'}).waitFor();
  await page.getByRole('heading',{name:'Review history',exact:true}).waitFor();
  await page.getByText('No saved reviews for this selection.',{exact:true}).waitFor();
 });
 await check('MRI loads and slice navigation works',async()=>{
  await page.waitForFunction(()=>{const image=document.querySelector('.image-area img');return image?.complete&&image.naturalWidth>0});
  const slider=page.getByRole('slider',{name:'Slice index'});
  await slider.fill('0');
  await page.getByRole('img',{name:'MRI slice 1',exact:true}).waitFor();
  await page.getByRole('combobox',{name:'Viewing plane'}).selectOption('0');
  await page.waitForFunction(()=>{const image=document.querySelector('.image-area img');return image?.complete&&image.naturalWidth>0});
 });
 await check('Synthetic protocol can be saved through the UI',async()=>{
  await page.getByLabel('Acquisition plane',{exact:true}).selectOption('Sagittal');
  await page.getByLabel('Fluid-sensitive sequence',{exact:true}).selectOption('1');
  await page.getByLabel('Knee side',{exact:true}).selectOption('L');
  await page.getByLabel('Protocol reviewer',{exact:true}).fill('Synthetic QA');
  await page.getByRole('button',{name:'Save sequence details'}).click();
  await page.getByText('Protocol saved.',{exact:true}).waitFor();
  const updated=await (await page.request.get(`${origin}/api/studies/${fixture}`)).json();
  assert.equal(updated.series[0].metadata.reviewer,'Synthetic QA');
  assert.equal(updated.series[0].metadata.protocol_reviewed,true);
 });
 await check('Validation errors persist across automatic refresh',async()=>{
  await page.getByRole('textbox',{name:'Reviewer',exact:true}).fill('Synthetic QA');
  await page.getByLabel('Reviewed state',{exact:true}).selectOption('present');
  await page.getByRole('button',{name:'Save review',exact:true}).click();
  const error=page.getByRole('alert').filter({hasText:'A mentioned state requires report evidence'});
  await error.waitFor();
  await page.waitForTimeout(6000);
  assert.equal(await error.isVisible(),true);
  await error.getByRole('button',{name:'Dismiss'}).click();
 });
 await page.screenshot({path:new URL('synthetic-study-desktop.png',output).pathname,fullPage:true});
 await page.setViewportSize({width:390,height:844});
 await page.screenshot({path:new URL('synthetic-study-mobile.png',output).pathname,fullPage:true});
 await check('Mobile content fits viewport',async()=>{
  const dimensions=await page.evaluate(()=>({width:document.documentElement.clientWidth,scroll:document.documentElement.scrollWidth}));
  assert.ok(dimensions.scroll<=dimensions.width+1,JSON.stringify(dimensions));
 });
 assert.deepEqual(errors,[]);
 await check('Reliability stage follows completed pooled experiments',async()=>{
  // Browser-only response fixtures: never insert synthetic experiments into the database.
  let experiment={id:'browser-status-fixture',name:'Browser status fixture',status:'running',arms:['pooled']};
  await page.route('**/api/experiments',route=>route.fulfill({json:[experiment]}));
  for(const [status,arms,expected] of [
   ['running',['pooled'],'Pending'],
   ['completed',['binary'],'Pending'],
   ['completed',['binary','pooled'],'Available']
  ]){
   experiment={...experiment,status,arms};
   await page.reload({waitUntil:'networkidle'});
   await page.getByRole('heading',{name:'Knee MRI assessment',level:1}).waitFor();
   await page.getByRole('button',{name:'Overview',exact:true}).click();
   await page.getByRole('heading',{name:'From reports to reliable evidence.',level:1}).waitFor();
   const stage=page.locator('.stage').filter({has:page.getByRole('heading',{name:'Reliability estimation',exact:true})});
   await stage.locator('.status').filter({hasText:expected}).waitFor();
  }
  await page.unroute('**/api/experiments');
 });
 assert.deepEqual(errors,[]);
 await page.setViewportSize({width:1440,height:1100});
 await check('Validation screen renders all five analysis views',async()=>{
  const live=await page.request.get(`${origin}/api/validation`);
  const mocked=live.status()!==200;
  if(mocked)await page.route('**/api/validation',route=>route.fulfill({json:validationFixture()}));
  try{
   await page.getByRole('button',{name:'Validation',exact:true}).click();
   await page.getByRole('heading',{name:'Validation',exact:true,level:1}).waitFor();
   await page.getByRole('heading',{name:'Why the ranking did not move: a straight-line result'}).waitFor();
   await page.getByRole('button',{name:'Missed findings',exact:true}).click();
   await page.getByRole('heading',{name:'Does a score know more than the report says?'}).waitFor();
   await page.getByRole('button',{name:'Reporting style',exact:true}).click();
   await page.getByRole('heading',{name:'Omission atlas: how often a present finding goes unmentioned'}).waitFor();
   await page.getByRole('button',{name:'External validation',exact:true}).click();
   await page.getByRole('heading',{name:/External validation · /}).waitFor();
   await page.getByRole('heading',{name:'Operating points at the new hospital'}).waitFor();
   await page.getByRole('button',{name:'State-of-the-art comparison',exact:true}).click();
   await page.getByRole('heading',{name:'Published noisy-label methods under the same protocol'}).waitFor();
   await page.getByRole('heading',{name:'Is the frozen image encoder the limit?'}).waitFor();
   await page.getByRole('button',{name:'Method depth',exact:true}).click();
   await page.getByRole('heading',{name:'Image-informed reliability targets'}).waitFor();
   await page.getByRole('button',{name:'Explanations',exact:true}).click();
   await page.getByRole('heading',{name:'Which MRI sequences the model depends on'}).waitFor();
  }finally{if(mocked)await page.unroute('**/api/validation');}
 });
 await check('Second look screen switches list kinds and filters',async()=>{
  const live=await page.request.get(`${origin}/api/second-look?kind=omitted&limit=30&checked_only=true`);
  const mocked=live.status()!==200;
  const seen=[];
  if(mocked){
   await page.route('**/api/second-look*',route=>{
    const params=new URL(route.request().url()).searchParams;
    const kind=params.get('kind')||'omitted';
    seen.push(Object.fromEntries(params));
    return route.fulfill({json:secondLookFixture(kind,params.get('finding'),params.get('language'))});
   });
  }
  try{
   await page.getByRole('button',{name:'Second look',exact:true}).click();
   await page.getByRole('heading',{name:'Second look',exact:true,level:1}).waitFor();
   await page.getByText('Unmentioned findings scored',{exact:true}).waitFor();
   await page.getByRole('heading',{name:'How far each finding could be checked'}).waitFor();
   await page.locator('.compact-table tbody tr').first().waitFor();
   await page.getByRole('button',{name:'Stated, not supported by images',exact:true}).click();
   await page.getByText('Stated findings scored',{exact:true}).waitFor();
   await page.locator('.second-look-filters select').first().selectOption('');
   await page.locator('.second-look-filters select').nth(1).selectOption('en');
   await page.locator('.compact-table tbody tr').first().waitFor();
   if(mocked){
    assert.ok(seen.some(q=>q.kind==='unconfirmed'),JSON.stringify(seen));
    assert.ok(seen.some(q=>q.language==='en'&&!q.checked_only),JSON.stringify(seen));
   }
  }finally{if(mocked)await page.unroute('**/api/second-look*');}
 });
 assert.deepEqual(errors,[]);
 await writeFile(new URL('result.json',output),JSON.stringify({status:'passed',fixture,checks,browser:await browser.version(),pageErrors:errors},null,2));
 console.log(JSON.stringify({status:'passed',checks,output:output.pathname}));
}catch(error){
 await writeFile(new URL('result.json',output),JSON.stringify({status:'failed',checks,error:String(error),pageErrors:errors},null,2));
 console.error(String(error));process.exitCode=1;
}finally{await browser.close()}

function validationFixture(){
 const four={macro_auc:0.731,worst_finding_auc:0.631,brier:0.188,ece:0.122};
 const arm={n:917,positives:227,auc:0.692,brier:0.21,ece:0.08,mean_probability:0.18,sensitivity_at_half:0.01,specificity_at_half:0.99,auc_interval:[0.648,0.735],brier_interval:[0.19,0.23]};
 const hit={hit_rate:0.12,chance_rate:0.18,hit_minus_chance_interval:[-0.09,-0.02]};
 const stratum={concordance:0.65,pairs:180,interval:[0.56,0.74]};
 return {
  experiment_id:'browser-validation-fixture',status:'Browser-only fixture',
  trust:{
   available:true,expert_studies:58,independent_groups:18,studies:4407,seeds:[2026,2027,2028],
   control:{max_abs_prediction_difference:{pooled:0}},
   arms:[{...four,key:'pooled',calibration_slope:0.95,calibration_slope_interval:[0.8,1.1],per_seed_brier:[0.188],per_seed_macro_auc:[0.731],minus_pooled:null,minus_binary:null}],
   theory:{rank_agreement:{binary_versus_pooled_mean:0.96,same_arm_mean:0.95},compression:{label_on_pooled_prediction_slope:1.15,label_on_pooled_prediction_interval:[0.9,1.4],label_on_standardised_prediction_slope:0.92,label_on_standardised_prediction_interval:[0.7,1.1]},findings:[{finding:'ACL',slope_A:0.72,offset_B:0.11,predicted_label_on_prediction_slope:1.39,measured_label_on_prediction_slope:1.2,binary_pooled_rank_correlation:0.96,same_arm_rank_correlation:0.95}]},
   beyond_report:{fused_style:{all_states:stratum,unmentioned:stratum,present:stratum},registered_target:{all_states:{concordance:0.5,pairs:180,interval:[0.5,0.5]},unmentioned:{concordance:0.5,pairs:180,interval:[0.5,0.5]},present:{concordance:0.5,pairs:180,interval:[0.5,0.5]}}},
   target_quality:{registered_target:{macro_auc:0.76,brier:0.15,log_loss:0.45,minus_registered:null},fused_style:{macro_auc:0.86,brier:0.14,log_loss:0.42,minus_registered:{macro_auc:[0.05,0.14],brier:[-0.02,0.01]}}},
   detection:{omitted:{cells:200,positives:28,base_rate:0.14,top_hits:{fused_style:{'10':6,'20':11,'40':18},registered_target:{'10':1.4,'20':2.8,'40':5.6}}},unconfirmed:{cells:150,positives:12,base_rate:0.08,top_hits:{fused_style:{'10':2,'20':4,'40':7},registered_target:{'10':0.8,'20':1.6,'40':3.2}}},note:'Browser fixture'},
   atlas:{rows:[{language:'all',finding:'ACL',studies:4407,unmentioned_share:0.03,model_prevalence:0.25,model_omission_rate:0.05,model_omission_interval:[0.02,0.09]}],expert_check:[{finding:'ACL',expert_positives:24,expert_omission_rate:0.04,expert_interval:[0.01,0.12],model_rate_all_studies:0.05,model_rate_expert_studies:0.04}],note:'Browser fixture'},
   reporting_habit:[{finding:'ACL',mention_share:0.97,sites:18,site_range:[0.85,0.97,1.0]}]
  },
  external:{available:true,dataset:{name:'KneeMRI (fixture)',doi:'10.5281/zenodo.14789903',licence:'CC BY-NC-ND 4.0',volumes:917,exams:917,sequence:'Sagittal PD-FS',diagnosis_counts:{'0':690,'1':172,'2':55}},input:'Single sagittal sequence',outcomes:{any_injury_vs_healthy:{pooled:arm},complete_rupture_vs_healthy:{pooled:{...arm,auc:0.813,auc_interval:[0.754,0.865]}}},in_domain_probe:{...arm,auc:0.75,note:'Fixture'},internal_reference:{expert_studies_with_sequence:56,arms:{pooled:{all_sequences:{auc:0.76,auc_interval:[0.64,0.87]},single_sequence:{auc:0.72,auc_interval:[0.59,0.84]}}}},literature:[],sensitivity:[],limits:['Browser fixture']},
  transfer:{available:true,target:0.9,exams:917,volumes:917,operating_points:{pooled:{at_half:{threshold:0.5,sensitivity:0.01,specificity:0.99},roc:[{false_positive_rate:0,true_positive_rate:0},{false_positive_rate:1,true_positive_rate:1}],ranking:{sensitivity_at_target_specificity:0.32,specificity_at_target_sensitivity:0.3,sensitivity_interval:[0.22,0.41],specificity_interval:[0.2,0.4]}}},adaptation:{note:'Fixture',repeats:20,rows:[{labelled_exams:10,methods:{zero_shot:{auc:{mean:0.692,low:0.65,high:0.73}},kneews_outputs:{auc:{mean:0.7,low:0.65,high:0.74}},from_scratch:{auc:{mean:0.64,low:0.56,high:0.71}}},calibrated_threshold:{sensitivity:{mean:0.31,low:0.2,high:0.4},specificity:{mean:0.9,low:0.86,high:0.93}},kneews_minus_scratch_auc:{mean:0.06,low:-0.02,high:0.14,share_of_draws_kneews_higher:0.85},recalibration_negative_slope_draws:0}]}},
  baselines:{available:true,expert_studies:58,seeds:[2026,2027,2028],control_max_difference:0,reference:{pooled:four,binary:{macro_auc:0.749,worst_finding_auc:0.609,brier:0.196,ece:0.162}},reference_per_finding_auc:{pooled:{ACL:0.78},binary:{ACL:0.79}},rows:[{key:'gce',name:'Generalized cross-entropy',reference:'Zhang and Sabuncu, NeurIPS 2018',seed_ensemble:{macro_auc:0.72,worst_finding_auc:0.58,brier:0.24,ece:0.19},per_finding_auc:{ACL:0.76},per_seed_macro_auc:[0.72],pooled_minus_baseline:{brier:[-0.07,-0.03],macro_auc:[-0.02,0.04]}}]},
  encoders:{available:true,reference:'dinov2_small',encoders:{dinov2_small:{name:'DINOv2 ViT-S/14',pretraining:'Natural images',embedding_dimension:384}},outcomes:{any_injury_vs_healthy:{dinov2_small:{...arm,auc:0.75}},complete_rupture_vs_healthy:{dinov2_small:{...arm,auc:0.85}}},limits:['Browser fixture']},
  depth:{available:true,reference:{pooled:four,binary:{macro_auc:0.749,worst_finding_auc:0.609,brier:0.196,ece:0.162}},pooling:[{...four,pooling:8,registered:true}],pooling_note:'Fixture',efficiency:[{expert_studies_for_reliability:58,all_available:true,repeats:1,macro_auc:{mean:0.731,sd:0.01},brier:{mean:0.188,sd:0.001},ece:{mean:0.122,sd:0.004}}],efficiency_note:'Fixture',image_informed:{seed_ensemble:four,minus_pooled:{brier:[-0.005,0.006],macro_auc:[-0.01,0.01]},minus_binary:{brier:[-0.02,0.004],macro_auc:[-0.03,0.01]},note:'Fixture'}},
  attribution:{available:true,expert_studies:58,arms:{pooled:{full_macro_auc:0.731,full_per_finding_auc:{ACL:0.78},slots:[{slot:1,name:'Sagittal fluid-sensitive',expert_studies_with_slot:56,mean_attention_when_present:0.34,only_macro_auc:0.7,only_per_finding_auc:{ACL:0.75},hidden_macro_auc:0.68,full_minus_hidden:{macro_auc:[0.01,0.08],brier:[-0.02,0]}}]}},slice_evidence:{all:{volumes:917,centre_slice:hit,any_input_slice:hit,distance_slices:{top_position:5.2,any_position:3.1,top_minus_any_interval:[1.2,2.9]}},by_diagnosis:{healthy:{volumes:690,centre_slice:hit,any_input_slice:hit,distance_slices:{top_position:5.3,any_position:3.1,top_minus_any_interval:null}}},mean_score_by_position:{healthy:Array(16).fill(0.15)},note:'Fixture'}}
 };
}

function secondLookFixture(kind,finding,language){
 return {
  kind,description:kind==='omitted'?'Report does not mention the finding':'Report states the finding; images do not support it',
  eligible_cells:1200,findings:['ACL','Synovitis'],languages:['en','es'],note:'Browser fixture',
  held_up:['Synovitis'],
  finding_check:[{finding:'Synovitis',expert_cells:30,true_cases:10,concordance:0.78,pairs:120,report_only_cells:1200,verdict:'held_up'}],
  expert_check:{cells:200,positives:28,base_rate:0.14,top_hits:{fused_style:{'20':11},registered_target:{'20':2.8}},within_state_concordance:{concordance:0.71,pairs:120,interval:[0.61,0.8]}},
  rows:[{rank:1,image_share_scored_lower:0.98,study_id:'second-look-fixture-001',finding:finding||'Synovitis',report_state:kind==='omitted'?'unmentioned':'present',language:language||'en',site:'site-a',probability_present:0.89,image_probability:0.82,report_trust:0.14,registered_target:0.14,other_findings_mentioned:5,site_mention_share:0.22,site_studies:45}]
 };
}
