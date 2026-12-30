const $=id=>document.getElementById(id),val=id=>+$(id).value
const {sin,cos,PI,sqrt,log}=Math,rad=PI/180,tilt=23*rad
// Reproducible synthetic draws, independent of the display controls.
let seed=761
function rand(){seed=seed*16807%2147483647;return seed/2147483647}
const Kz=100,M=32,sd=.25
const features=[.7,-.9,1]
const center=[(features[0]+features[2])/2,(features[1]-features[2])/2]
function normal(){
 const r=sqrt(-2*log(rand())),t=2*PI*rand()
 return [r*cos(t),r*sin(t)]
}
function posterior([mx,my]){
 return Array.from({length:Kz},()=>{
   const [u,v]=normal()
   return [mx+sd*u,my+sd*v]
 })
}
const dirs=Array.from({length:M},()=>rand()*2*PI).sort((a,b)=>a-b)
function T(x,y,a){return (x*cos(a)+y*sin(a))**2/(cos(a)**2+.36*sin(a)**2)}
function score(draws){
 const means=dirs.map(a=>draws.reduce((sum,[x,y])=>sum+T(x,y,a),0)/draws.length)
 return means.reduce((s,v)=>s+v,0)/means.length
}
const draws=posterior(center)
const testScore=score(draws)
// Match the synthetic majority's marginal latent covariance diag(1, .36).
const majority=Array.from({length:99},()=>{
 const [u,v]=normal()
 return [u*sqrt(1-sd**2),v*sqrt(.36-sd**2)]
})
const cal=majority.map(mu=>score(posterior(mu)))
let cloud=''
for(let i=1;i<=20;i++){
 const r=13*i
 cloud+='<ellipse rx="'+r+'" ry="'+r*.6+'" fill="none" stroke="#416bb5" stroke-width="'+(i%5?0.85:1.45)+'" opacity="'+(.73-i*.025)+'"/>'
}
cloud+='<circle cx="'+78*center[0]+'" cy="'+(-78*center[1])+'" r="'+(2*78*sd)+'" fill="#f76a11" fill-opacity=".05" stroke="#d2591d" stroke-dasharray="4 3"/>'
for(const [x,y] of draws){
 cloud+='<circle cx="'+78*x+'" cy="'+(-78*y)+'" r="2.7" fill="#df541c" opacity=".65"/>'
}
$('cloud').innerHTML=cloud
const demo=$('plot').cloneNode(true)
demo.id='demo'
demo.setAttribute('viewBox','0 -14 560 464')

demo.querySelector('#cloud').removeAttribute('id')
demo.querySelector('#overlay').id='second'
$('mirror').append(demo)
const fmt=n=>n.toFixed(2)
const cell=(name,v)=>'<div>'+name+'<b>'+v+'</b></div>'
const mx=78*(center[0]*cos(tilt)-center[1]*sin(tilt))
const my=-78*(center[0]*sin(tilt)+center[1]*cos(tilt))
const heroPosterior=`<g pointer-events="none" fill="none" stroke-width="1.5">
 <path d="M-117 -92L-152 -150H-180" stroke="#244ea3"/>
 <image href="assets/math/eq16.svg" x="-257" y="-186" width="157" height="29" aria-label="Gaussian majority reference"/>
 <path d="M${mx+30} ${my+39} L165 154H202" stroke="#a33b0c"/>
 <image href="assets/math/eq19.svg" x="137" y="164" width="112" height="32" aria-label="Posterior q phi of z given x"/>
</g>`
const meanMarkers=`<g pointer-events="none">
 <path d="M0 0L-52 -32" stroke="#244ea3" stroke-width="1.5"/>
 <circle r="5.5" fill="#244ea3" stroke="white" stroke-width="2"/>
 <rect x="-100" y="-45" width="48" height="24" fill="white" opacity=".94"/>
 <image href="assets/math/eq11.svg" x="-97" y="-42" width="41" height="18"/>
 <g transform="translate(${mx} ${my})">
  <path d="M28 41L45 65H58" fill="none" stroke="#a33b0c" stroke-width="1.5"/>
  <path d="M0 -7L7 0L0 7L-7 0Z" stroke="white" stroke-width="1.6" fill="#a33b0c"/>
  <rect x="58" y="50" width="70" height="30" fill="white" opacity=".94"/>
  <image href="assets/math/eq12.svg" x="62" y="52" width="62" height="26"/>
 </g></g>`
function draw(){
 const [x,y]=draws[val('draw')-1],a=dirs[val('rotate')-1],b=a+tilt,u=cos(b),v=-sin(b)
 const X=78*(x*cos(tilt)-y*sin(tilt)),Y=-78*(x*sin(tilt)+y*cos(tilt))
 const d=X*u+Y*v,p=d*u,q=d*v,axisLength=Math.min(248/Math.abs(u),185/Math.abs(v))
 const t=T(x,y,a),s=testScore
 const ink='#242937'
 const line=(x1,y1,x2,y2,dash='')=>`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${ink}" stroke-width="2" stroke-dasharray="${dash}"/>`
 const label=(x,y,str,color=ink)=>`<text x="${x}" y="${y}" font-size="23" font-style="italic" font-family="Georgia" stroke="#ffffff" stroke-width="5" paint-order="stroke" fill="${color}">${str}</text>`
 const overlay=(markers,detail=false)=>`<g transform="translate(272 218)">${line(-axisLength*u,-axisLength*v,axisLength*u,axisLength*v)}${line(X,Y,p,q,'5 5')}
 <path transform="translate(${axisLength*u} ${axisLength*v}) rotate(${-b/rad})" d="M5 0L-10 -5V5Z" fill="${ink}"/>
 ${detail?label(axisLength*u+7,axisLength*v+6,'a'):''}

 <circle cx="${p}" cy="${q}" r="5" fill="white" stroke="${ink}" stroke-width="2"/>
 <g transform="translate(${X} ${Y})" ><circle r="18" fill="#fa5a21" opacity=".2"/><circle r="9" fill="#ed5727" stroke="white" stroke-width="2"/>${detail?label(X>235?-27:14,Y<-170?20:-10,'z','#c7440c'):''}</g>${markers}</g>`
 $('overlay').innerHTML=overlay(heroPosterior)
 $('second').innerHTML=overlay(meanMarkers,true)
 $('deg').value=val('rotate')+' / '+M
 $('theta').value=val('rotate')+' / '+M+' · '+(a/rad).toFixed(2)+'°'
 $('drawIndex').value=val('draw')+' / '+draws.length
 $('stat').textContent='T = '+fmt(t)
 $('coords').value='('+fmt(x)+', '+fmt(y)+')ᵀ'
 const values=[(d/78)**2,cos(a)**2+.36*sin(a)**2,t,s]
 values.forEach((value,i)=>$('n'+(i+1)).textContent=value.toFixed(2))
 const n=val('size'),delta=val('delta'),k=Math.ceil((100-delta)*(n+1)/100)
 const sorted=cal.slice(0,n).sort((a,b)=>a-b),tau=sorted[k-1]??Infinity
 $('rate').value=delta+'%'
 encode(x,y)
 calibration(sorted,tau,s,k)
}
function encode(x,y){
 const [m1,m2]=center
 $('inputVec').textContent='('+features.map(fmt).join(', ')+')'
 $('features').innerHTML=features.map(v=>`<i style="height:${Math.abs(v)*14}px;transform:translateY(${-v*7}px)"></i>`).join('')
 $('mu').innerHTML='μ<sub>φ</sub>(x) = ('+fmt(m1)+', '+fmt(m2)+')'
 $('noise').textContent='ε = ('+fmt(4*(x-m1))+', '+fmt(4*(y-m2))+')'
 $('latentVec').textContent='('+fmt(x)+', '+fmt(y)+')'
 $('drawPoint').innerHTML=`<path stroke="#bbc4d5" d="M0 31H114M57 1V61"/><circle cx="${57+x*15}" cy="${31-y*15}" r="4.5" fill="#df542e"/>`
}
function regionLabel(x,y,action,prediction,color,stacked){
 const label=stacked
   ? `<tspan x="${x}" dy="-16">${action}</tspan><tspan x="${x}" dy="17">↓</tspan><tspan x="${x}" dy="17">${prediction}</tspan>`
   : `${action} → ${prediction}`
 return `<text x="${x}" y="${y}" fill="${color}" font-size="${stacked?13:14}">${label}</text>`
}
function calibration(sorted,tau,s,k){
 const n=sorted.length,finite=Number.isFinite(tau),minor=s>tau
 const cutoff=Array.from({length:25},(_,i)=>i+1).find(d=>s>(sorted[Math.ceil((100-d)*(n+1)/100)-1]??Infinity))
 $('hint').textContent=!cutoff?'This score stays below or at the threshold across the slider range. ':cutoff===1?'This score exceeds the threshold across the slider range. ':'For this sample, the prediction switches from Majority to Minority as δ rises from '+(cutoff-1)+'% to '+cutoff+'%.'
 const svg=$('calibrationPlot'),w=Math.max(385,svg.clientWidth),compact=w<560
 const left=compact?46:60,right=w-16,top=86,base=266
 // A fixed log scale keeps the test point stationary across all calibration settings.
 const X=value=>left+(right-left)*(Math.log10(value)+1.5)/2.5
 const Y=rank=>base-(base-top)*rank/n
 const tx=X(s),boundary=finite?X(tau):right
 const ticks=compact?[.05,.1,.5,1,10]:[.05,.1,.2,.5,1,2,5,10]
 const ranks=[0,...[.25,.5,.75].map(f=>Math.round(n*f)),n]
 const curve=sorted.map((v,i)=>`H${X(v)}V${Y(i+1)}`).join('')
 const placeRight=finite && boundary>tx && boundary-tx<76
 const label='τ = '+(finite?tau.toFixed(2):'∞')
 const comparison=`S(x) = ${s.toFixed(2)} ${minor?'&gt;':'≤'} τ`
 svg.setAttribute('viewBox',`0 0 ${w} 320`)
 svg.setAttribute('aria-label',`Calibration rank versus score on a log scale. ${label}. Test score ${s.toFixed(2)}, predicted ${minor?'minority':'majority'}.`)
 svg.innerHTML=`<g font-family="Arial" font-size="14" fill="#354363">
 <rect x="${left}" y="${top}" width="${boundary-left}" height="${base-top}" fill="#eef4ff"/>
 <rect x="${boundary}" y="${top}" width="${right-boundary}" height="${base-top}" fill="#fff1e9"/>
 ${ranks.map(i=>`<path d="M${left} ${Y(i)}H${right}" stroke="#d3dcea"/><text x="${left-7}" y="${Y(i)+4}" text-anchor="end">${i}</text>`).join('')}
 <path d="M${left} ${base}${curve}H${right}" fill="none" stroke="#284679" stroke-width="2" stroke-linejoin="round"/>
 ${sorted.map((v,i)=>`<circle cx="${X(v)}" cy="${Y(i+1)}" r="4" fill="transparent"><title>Rank ${i+1} · S = ${v.toFixed(2)}</title></circle>`).join('')}
 ${finite?`<path d="M${boundary} 67V${base}" stroke="#161e2f" stroke-width="1.6" stroke-dasharray="5 4"/>`:''}
 <path d="M${tx} 35V${top}" stroke="#dc5318" stroke-width="1.6"/>
 <path d="M${tx} ${top}V${base}" stroke="#dc5318" stroke-width="1.5" stroke-dasharray="3 4"/>
 <text x="${boundary+(placeRight?7:-7)}" y="73" font-size="${compact?12:14}" text-anchor="${placeRight?'start':'end'}" stroke="white" stroke-width="4" paint-order="stroke">${label}</text>
 <text x="${tx}" y="17" text-anchor="middle" font-weight="bold">Test Sample</text>
 <circle cx="${tx}" cy="35" r="6" fill="#df5318"/>
 <text x="${tx+18}" y="40" font-family="Georgia" font-size="${compact?14:16}" fill="#191d26">${comparison}</text>
 <g text-anchor="middle">
 ${regionLabel(left+(Math.min(tx,boundary)-left)*.32,121,'Accept','Majority','#244ea3',compact)}
 ${finite?regionLabel((Math.max(tx,boundary)+right)/2,222,'Reject','Minority','#a43d10',right-Math.max(tx,boundary)<145):''}
 <text transform="translate(14 176) rotate(-90)">Calibration rank</text>
 ${ticks.map(v=>`<path d="M${X(v)} ${base}v5" stroke="#687488"/><text x="${X(v)}" y="288" text-anchor="${v===10?'end':'middle'}">${fmt(v)}</text>`).join('')}
 <text x="${(left+right)/2}" y="312">Score S(x) · log scale</text></g></g>`
 $('decision').innerHTML=cell('Rank k',k)+cell('Threshold τ',finite?tau.toFixed(2):'∞')+cell('Test score S(x)',s.toFixed(2))+
 `<div class="verdict ${minor?'minority':'majority'}">Prediction<div class="prediction-value"><b>${minor?'Minority':'Majority'}</b><small>S(x) ${minor?'&gt;':'≤'} τ</small></div></div>`
}
window.addEventListener('resize',draw)
for(const svg of [$('plot'),demo]){
 svg.onclick=e=>{
   const pos=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse())
   const dx=pos.x-272,dy=218-pos.y
   const u=dx*cos(tilt)+dy*sin(tilt),v=dy*cos(tilt)-dx*sin(tilt)
   let closest=20
   draws.forEach(([x,y],i)=>{
     const distance=Math.hypot(78*x-u,78*y-v)
     if(distance<closest){closest=distance;$('draw').value=i+1}
   })
   draw()
 }
}
for(const id of ['angle','rotate','draw','size','delta'])$(id).oninput=()=>{
 if(id==='rotate'||id==='angle')$('angle').value=$('rotate').value=val(id)
 draw()
}
$('reset').onclick=()=>{
 document.querySelectorAll('input').forEach(e=>e.value=e.defaultValue)
 $('size').value=99;draw()
}
const names=['DevNet','FeaWAD','DeepSAD','PReNet','DeepSVDD','Focal Loss','LDAM','SMOTE','Weighted CE','VAE-Inf']
function chart(){
 const i=val('dataset')
 const metrics=scores.slice(3*i,3*i+3)
 const best=metrics.map(row=>Math.max(...row.map(pair=>Number(pair[0]))))
 const order=names.map((_,k)=>k).sort((a,b)=>metrics[1][b][0]-metrics[1][a][0])
 const rows=order.map(k=>`<tr class="${k===9?'ours':''}"><th scope="row">${names[k]}</th>`+
   metrics.map((row,j)=>{
     const [m,sd]=row[k]
     return `<td class="${Number(m)===best[j]?'best':''}"><span>${m} <small>± ${sd}</small></span><i><em style="width:${m}%"></em></i></td>`
   }).join('')+'</tr>').join('')
 $('chart').innerHTML='<table><thead><tr><th>Method</th><th>AUC-ROC ↑</th><th>AUC-PR ↑</th><th>F1-score ↑</th></tr></thead><tbody>'+rows+'</tbody></table>'
 $('note').textContent=(i<5?'Table 1 · Ten independent runs. Percentages in the selector indicate minority share.':i===5?'Table 2 · All 33 one-vs-rest TCGA tasks.':'Table 2 · Five selected TCGA cancer types with minority share ≤ 1%.')+' Mean ± standard deviation (%). Bold means indicate the best result in each column. Rows are sorted by AUC-PR.'
}
$('dataset').onchange=chart
$('copy').onclick=async()=>{
 try{await navigator.clipboard.writeText($('bib').textContent);$('copy').textContent='Copied ✓'}
 catch{const r=document.createRange();r.selectNodeContents($('bib'));getSelection().removeAllRanges();getSelection().addRange(r);$('copy').textContent=document.execCommand('copy')?'Copied ✓':'Selected · Press Ctrl/Cmd + C'}
}
draw();chart()
for(const img of document.querySelectorAll('#numbers .eq')){
 img.tabIndex=0
 img.setAttribute('role','button')
 img.setAttribute('aria-label','Enlarge formula: '+img.alt)
 img.onclick=()=>{
   const large=$('enlarged').querySelector('img')
   large.src=img.src
   large.alt=img.alt
   $('enlarged').showModal()
 }
 img.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();img.click()}}
}

// The collapsed marks and expanded labels share a single scroll position.
const rail=$('outline'),toggle=$('outlineToggle'),menu=$('sections')
const entries=[...menu.querySelectorAll('a')].map(link=>{
 const mark=document.createElement('span')
 toggle.append(mark)
 return {link,mark,section:$(link.hash.slice(1))}
})
function trackSection(){
 const bottom=window.scrollY+innerHeight>=document.documentElement.scrollHeight-2
 const active=bottom?entries.at(-1):entries.filter(e=>e.section.getBoundingClientRect().top<=innerHeight*.25).at(-1)||entries[0]
 const visible=scrollY>0 && active!==entries[0]
 rail.classList.toggle('visible',visible)
 rail.inert=!visible
 if(!visible)showOutline(false)
 for(const entry of entries){
   entry.mark.classList.toggle('current',entry===active)
   if(entry===active)entry.link.setAttribute('aria-current','location')
   else entry.link.removeAttribute('aria-current')
 }
 toggle.setAttribute('aria-label','Section menu · '+active.link.textContent)
}
function showOutline(open){
 rail.classList.toggle('open',open)
 toggle.setAttribute('aria-expanded',String(open))
 menu.inert=!open
}
let closeTimer
rail.onpointerenter=e=>{
 clearTimeout(closeTimer)
 if(e.pointerType==='mouse'&&!rail.inert)showOutline(true)
}
rail.onpointerleave=e=>{if(e.pointerType==='mouse')closeTimer=setTimeout(()=>showOutline(false),90)}
toggle.onclick=e=>showOutline(e.pointerType==='mouse'||menu.inert)
menu.onclick=()=>showOutline(false)
rail.onkeydown=e=>{if(e.key==='Escape'){showOutline(false);toggle.focus()}}
rail.onfocusout=e=>{if(!rail.contains(e.relatedTarget))showOutline(false)}
document.addEventListener('pointerdown',e=>{if(!rail.contains(e.target))showOutline(false)})
window.addEventListener('scroll',trackSection,{passive:true})
window.addEventListener('resize',trackSection)
window.addEventListener('load',trackSection)
trackSection()

const figureView=$('figureView'),figureScroll=figureView.querySelector('.figure-scroll')
$('figureOpen').onclick=()=>{
 figureScroll.classList.remove('zoomed')
 $('zoomFigure').textContent='Zoom in'
 figureView.showModal()
 figureScroll.scrollTo(0,0)
}
$('zoomFigure').onclick=figureScroll.querySelector('img').onclick=()=>{
 const zoomed=figureScroll.classList.toggle('zoomed')
 $('zoomFigure').textContent=zoomed?'Fit to view':'Zoom in'
}
figureView.onclick=e=>{
 if(e.target===figureView)figureView.close()
}
