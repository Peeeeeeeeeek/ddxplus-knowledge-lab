/* 从零教程的最小前端。将数据、核心算法与 DOM 连接起来。 */
const data=KR.decode(window.DDXPLUS), $=id=>document.getElementById(id);
const names=Object.fromEntries(DDXPLUS.diseases.map(d=>[d.k,d.n]));
const features=Object.fromEntries(data.features.map(f=>[f.k,f.n]));
const bn=KR.estimateBN(data.train,data.features,data.labels);KR.validate(bn);
let tree,evidence={},result;
$('patient').innerHTML=data.test.slice(0,10).map((r,i)=>`<option value="${i}">${r.id}</option>`).join('');
function load(){const p=data.test[+$('patient').value];evidence=Object.fromEntries(DDXPLUS.features.map(f=>[f.k,p.x[f.k]]));run();}
function train(){tree=KR.buildTree(data.train,data.features.map(f=>f.k),{maxDepth:+$('depth').value,minLeaf:8});run();}
function run(){
 const p=data.test[+$('patient').value];
 const b=KR.infer(bn,'Disease',evidence);
 const d=KR.predict(tree,{...evidence,age:p.x.age,sex:p.x.sex});
 const evaluation=KR.evaluate(data.test,data.labels,r=>KR.predict(tree,r.x).label);
 result={disclaimer:'仅用于教学，不构成任何形式的医疗建议或临床决策依据。',id:p.id,gold:p.y,evidence,bn:b,dt:d,evaluation,tree,rules:KR.rules(tree)};
 $('inputs').innerHTML=DDXPLUS.features.map(f=>`<label>${f.n} <select data-key="${f.k}">${['?',1,0].map(v=>`<option value="${v}" ${evidence[f.k]===v||(v==='?'&&evidence[f.k]===undefined)?'selected':''}>${v}</option>`).join('')}</select></label>`).join('');
 $('inputs').querySelectorAll('select').forEach(s=>s.onchange=()=>{s.value==='?'?delete evidence[s.dataset.key]:evidence[s.dataset.key]=+s.value;run();});
 $('bars').innerHTML=b.posterior.map(r=>`<p>${names[r.value]} ${(100*r.p).toFixed(1)}%<i class="bar" style="width:${100*r.p}%"></i></p>`).join('');
 $('model').textContent=JSON.stringify(bn,null,2);
 $('trace').textContent=JSON.stringify({消元顺序:b.order,中间因子:b.trace,z:b.z},null,2);
 $('path').textContent=d.path.map(s=>features[s.feature]+'='+s.value).join(' → ')+' → '+names[d.label]+(d.fallback?'（未知值回退）':'');
 // SVG 可视化直接消费真实路径，没有单独硬编码一棵树。
 const nodes=d.path.map(s=>features[s.feature]+' = '+s.value).concat(names[d.label]);
 $('tree').setAttribute('viewBox',`0 0 900 ${nodes.length*60}`);
 $('tree').innerHTML=nodes.map((text,i)=>`<g transform="translate(20,${i*60})"><path d="M200 0 V12" stroke="#aaa"/><rect y="12" width="400" height="40" rx="8" fill="#eeebff" stroke="#6655db"/><text x="200" y="38" text-anchor="middle">${text}</text></g>`).join('');
 $('metrics').textContent=JSON.stringify({测试准确率:evaluation.accuracy,混淆矩阵:evaluation.matrix,规模:KR.size(tree),叶节点分布:d.node.counts},null,2);
}
$('patient').onchange=load;$('run').onclick=run;$('retrain').onclick=train;
$('unknown').onclick=()=>{for(const k in evidence)if(evidence[k]===0)delete evidence[k];run();};
$('download').onclick=()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='my-experiment.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
// 先建模型再加载病例，避免 tree 尚未初始化时预测。
tree=KR.buildTree(data.train,data.features.map(f=>f.k),{maxDepth:4,minLeaf:8});load();
