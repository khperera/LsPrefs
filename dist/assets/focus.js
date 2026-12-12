(async()=>{
 try{
 const [base,data,gifts]=await Promise.all(['data/leandra.json','data/islands-1-2-40.json','data/gift-picks.json'].map(u=>fetch(u).then(r=>{if(!r.ok)throw Error('Could not load the book data.');return r.json()})));
 const el=id=>document.getElementById(id),books=base.books,groups=data.groups,coords=base.island_maps.plus250.tight,fitids=base.density_islands.fit_book_ids;
 const original=fitids.map(id=>books[id]),rated=books.filter(b=>b.kind==='Book'&&b.rating!==null),groupOf=id=>groups.find(g=>g.member_ids.includes(id));
 const chosen=[gifts.books[0],data.books.find(b=>b.code==='M4')];chosen[1].cover=gifts.books[1].cover;
 let selected=chosen[0],zoom=false,tourRun=0,touring=false,tourView=null,revealed=false;
 const giftMode=()=>document.body.classList.contains('gift-mode');
 const reducedMotion=window.matchMedia('(prefers-reduced-motion: reduce)');
 function stopTour(){tourRun++;touring=false;d3.select('#focus-chart svg').interrupt('chosen-tour');el('chosen-stop').hidden=true;el('chosen-play').textContent='Replay chosen books ↗'}
 function clearTour(){stopTour();tourView=null;el('chosen-status').hidden=true}
 const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
 async function playChosen(){
  el('chosen-stop').textContent='Stop animation';
  clearTour();zoom=false;el('focus-literary').checked=true;el('focus-memoir').checked=true;draw();
  const run=++tourRun;touring=true;el('chosen-status').hidden=false;el('chosen-stop').hidden=false;
  el('chosen-play').textContent='Replay chosen books ↗';
  el('chosen-status').scrollIntoView({behavior:reducedMotion.matches?'instant':'smooth',block:'start'});
  const svg=d3.select('#focus-chart svg');
  const frame=items=>{const pts=items.map(b=>tourView.point(b)),xx=d3.extent(pts,p=>p[0]),yy=d3.extent(pts,p=>p[1]);let w=Math.max(tourView.width*.42,(xx[1]-xx[0])+140),h=Math.max(tourView.height*.42,(yy[1]-yy[0])+140);const ratio=tourView.width/tourView.height;if(w/h<ratio)w=h*ratio;else h=w/ratio;return [(xx[0]+xx[1]-w)/2,(yy[0]+yy[1]-h)/2,w,h].join(' ')};
  const steps=[
   {items:chosen,title:'These are your chosen books.',sub:'1 · Yellowface     2 · A Ghost in the Throat',step:'YOUR TWO PICKS',full:true},
   {items:[chosen[0]],title:chosen[0].title,sub:'R. F. Kuang · Island 1: Literary Lives and Memory',step:'1 OF 2'},
   {items:[chosen[1]],title:chosen[1].title,sub:'Doireann Ní Ghríofa · Island 2: Memoir',step:'2 OF 2'},
   {items:chosen,title:'Your next two stories, together.',sub:'1 · Yellowface     2 · A Ghost in the Throat',step:'YOUR CHOSEN BOOKS'}
  ];
  try{for(const step of steps){
   if(run!==tourRun)return;
   el('chosen-step').textContent=step.step;el('chosen-caption').textContent=step.title;el('chosen-context').textContent=step.sub;el('chosen-covers').replaceChildren();for(const b of step.items){const img=document.createElement('img');img.src=b.cover;img.alt=b.title+' book cover';el('chosen-covers').append(img)}
   if(step.items.length===1){selected=step.items[0];detail();table()}
   svg.selectAll('.focus-new-mark').attr('opacity',b=>chosen.includes(b)?1:.15);
   svg.selectAll('.chosen-ring').attr('stroke-width',b=>step.items.includes(b)?3:1.5);
   if(reducedMotion.matches)svg.attr('viewBox',frame(chosen));
   else await svg.transition('chosen-tour').duration(step.full?400:1600).ease(d3.easeCubicInOut).attr('viewBox',step.full?`0 0 ${tourView.width} ${tourView.height}`:frame(step.items)).end();
   if(reducedMotion.matches)break;
   await pause(step.full?1700:2100);
  }}catch(e){if(run===tourRun)throw e}
  if(run===tourRun){touring=false;el('chosen-stop').hidden=true;if(reducedMotion.matches){el('chosen-step').textContent='YOUR CHOSEN BOOKS';el('chosen-caption').textContent='Your next two stories, together.';el('chosen-context').textContent='1 · Yellowface     2 · A Ghost in the Throat'}}
 }

 const shown=()=>[...data.books,...((!giftMode()||revealed)&&el('focus-literary').checked?[chosen[0]]:[])].filter(b=>el(b.target===1?'focus-literary':'focus-memoir').checked);
 const lo=[d3.min(fitids,i=>coords[i][0]),d3.min(fitids,i=>coords[i][1])],hi=[d3.max(fitids,i=>coords[i][0]),d3.max(fitids,i=>coords[i][1])],pad=lo.map((v,i)=>(hi[i]-v)*.08);
 const uv=p=>p.map((v,i)=>(i?9/446:9/769)+(v-lo[i]+pad[i])/(hi[i]-lo[i]+2*pad[i])*(1-18/(i?446:769)));
 const radius=.06,ratedPoints=rated.map(b=>({...b,uv:uv(coords[b.id])}));
 // Original default heat filter, evaluated against the same fixed plot space.
 const omitted=new Set();
 for(const b of ratedPoints){const near=ratedPoints.filter(n=>n.id!==b.id).map(n=>({...n,d:(n.uv[0]-b.uv[0])**2+(n.uv[1]-b.uv[1])**2})).sort((a,b)=>a.d-b.d).slice(0,7);if(near.length<7||near[6].d>(2*radius)**2)continue;const median=d3.median(near,n=>n.rating),mad=d3.median(near,n=>Math.abs(n.rating-median)),gap=Math.abs(b.rating-median);if(near.filter(n=>Math.abs(n.rating-median)<=.5).length>=6&&gap>=1.5&&gap/Math.max(.5,1.4826*mad)>=3)omitted.add(b.id)}
 const heatPoints=ratedPoints.filter(b=>!omitted.has(b.id));
 const heatAt=p=>{const q=uv(p);let nearest=null,dist=Infinity;for(const b of heatPoints){const d=(q[0]-b.uv[0])**2+(q[1]-b.uv[1])**2;if(d<dist){dist=d;nearest=b}}const group=groupOf(nearest.id)?.number??'noise'+nearest.id;let sum=0,total=0;for(const b of heatPoints){if((groupOf(b.id)?.number??'noise'+b.id)!==group)continue;const d=(q[0]-b.uv[0])**2+(q[1]-b.uv[1])**2;if(d>9*radius**2)continue;const w=Math.exp(-d/(2*radius**2));sum+=w*b.rating;total+=w}return {mean:total?sum/total:3,weight:total}};
 function choose(b,scroll=false){clearTour();selected=b;detail();table();draw();if(scroll){el('focus-detail').setAttribute('tabindex','-1');el('focus-detail').focus({preventScroll:true});el('focus-detail').scrollIntoView({behavior:'smooth',block:'nearest'})}}
 function draw(){
  if(tourView)clearTour();
  const holder=el('focus-chart'),width=holder.clientWidth||760,height=width<500?460:500;holder.replaceChildren();const visible=shown();
  let xd=[lo[0]-pad[0],hi[0]+pad[0]],yd=[lo[1]-pad[1],hi[1]+pad[1]];
  if(zoom&&visible.length){const xx=d3.extent(visible,b=>b.coord[0]),yy=d3.extent(visible,b=>b.coord[1]),px=Math.max(.6,(xx[1]-xx[0])*.2),py=Math.max(.6,(yy[1]-yy[0])*.2);xd=[xx[0]-px,xx[1]+px];yd=[yy[0]-py,yy[1]+py]}
  const x=d3.scaleLinear().domain(xd).range([20,width-20]),y=d3.scaleLinear().domain(yd).range([height-20,20]);
  tourView={width,height,point:b=>[x(b.coord[0]),y(b.coord[1])]};
  const svg=d3.select(holder).append('svg').attr('class','focus-plot').attr('viewBox',`0 0 ${width} ${height}`).attr('role','img').attr('aria-label',giftMode()&&!revealed?'Your story map, with eight numbered islands and a heatmap of your book ratings.':'New books projected onto the original atlas, with numbered rings for your two chosen books.');
  svg.append('title').text('New books on the original Nomic story map');
  svg.append('defs').append('clipPath').attr('id','focus-clip').append('rect').attr('width',width).attr('height',height);
  const layers=svg.append('g').attr('clip-path','url(#focus-clip)'),cells=[],nx=80,ny=55;
  for(let iy=0;iy<ny;iy++)for(let ix=0;ix<nx;ix++){const px=(ix+.5)*width/nx,py=(iy+.5)*height/ny,h=heatAt([x.invert(px),y.invert(py)]);if(h.weight<.6)continue;const contrast=Math.min(1,Math.abs(h.mean-3)/(h.mean>=3?2:2.5)),tone=h.mean>=3?'#ef4934':'#2855e8';cells.push({x:ix*width/nx,y:iy*height/ny,fill:d3.interpolateRgb('#fff',tone)(contrast**.45),opacity:.95*Math.sqrt(Math.min(1,(h.weight-.6)/1.2))})}
  layers.append('g').attr('class','focus-heat-cells').style('filter','blur(4px)').selectAll('rect').data(cells).join('rect').attr('x',d=>d.x).attr('y',d=>d.y).attr('width',width/nx+.2).attr('height',height/ny+.2).attr('fill',d=>d.fill).attr('opacity',d=>d.opacity);
  const refs=original.filter(b=>b.status!=='Read'&&b.status!=='Wishlist');
  layers.append('g').selectAll('circle').data(refs).join('circle').attr('cx',b=>x(coords[b.id][0])).attr('cy',b=>y(coords[b.id][1])).attr('r',3).attr('fill','#8f9db0').attr('opacity',.12);
  // The same local-neighborhood union outlines used by the default atlas.
  for(const g of groups){const pts=g.member_ids.map(i=>[x(coords[i][0]),y(coords[i][1])]),cell=3,nx=Math.ceil(width/cell),ny=Math.ceil(height/cell),values=new Float32Array(nx*ny),eps=base.density_islands.views.tight.parameters.eps,r=Math.max(8,Math.min(24,.55*eps*Math.min(Math.abs(x(1)-x(0)),Math.abs(y(1)-y(0)))));
   for(const [px,py]of pts)for(let iy=Math.max(0,Math.floor((py-r)/cell));iy<=Math.min(ny-1,Math.ceil((py+r)/cell));iy++)for(let ix=Math.max(0,Math.floor((px-r)/cell));ix<=Math.min(nx-1,Math.ceil((px+r)/cell));ix++)if(((ix+.5)*cell-px)**2+((iy+.5)*cell-py)**2<=r*r)values[iy*nx+ix]=1;
   const shape=d3.contours().size([nx,ny]).thresholds([.5])(values)[0];layers.append('path').attr('d',d3.geoPath(d3.geoIdentity().scale(cell))(shape)).attr('fill','none').attr('stroke',g.color).attr('stroke-width',1.4).attr('opacity',.55);
  }
  layers.append('g').selectAll('path').data(original.filter(b=>b.status==='Read'||b.status==='Wishlist')).join('path').attr('d',b=>d3.symbol().type(b.status==='Read'?d3.symbolStar:d3.symbolDiamond).size(b.status==='Read'?100:80)()).attr('transform',b=>`translate(${x(coords[b.id][0])},${y(coords[b.id][1])})`).attr('fill',b=>b.status==='Wishlist'?'none':groupOf(b.id)?.color||'#8f9db0').attr('stroke','#172344').attr('stroke-width',1).attr('opacity',.45);
  for(const g of groups){const members=g.member_ids.map(i=>coords[i]),cx=d3.mean(members,p=>p[0]),cy=d3.mean(members,p=>p[1]);if(x(cx)<14||x(cx)>width-14||y(cy)<14||y(cy)>height-14)continue;const marker=layers.append('g').attr('transform',`translate(${x(cx)},${y(cy)})`).attr('class','focus-island-marker');marker.append('circle').attr('r',12).attr('fill','white').attr('stroke',g.color).attr('stroke-width',1.5);marker.append('text').attr('y',4).attr('text-anchor','middle').attr('fill',g.color).attr('font-size',12).attr('font-weight',700).text(g.number);marker.append('title').text(g.number+'. '+g.name)}
  const marks=layers.append('g').selectAll('g').data([...visible.filter(b=>b!==selected),...visible.filter(b=>b===selected)]).join('g').attr('class',b=>'focus-new-mark'+(chosen.includes(b)?' is-chosen':'')).attr('transform',b=>`translate(${x(b.coord[0])},${y(b.coord[1])})`).attr('role','button').attr('tabindex',0).attr('aria-label',b=>giftMode()&&!revealed?'New book':b.code+': '+b.title).attr('aria-pressed',b=>String(b===selected)).on('click',(e,b)=>choose(b)).on('keydown',(e,b)=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();choose(b)}});
  marks.append('circle').attr('r',b=>b===selected?8:5.5).attr('fill',b=>groups[b.target-1].color).attr('stroke',b=>b===selected?'#172344':'white').attr('stroke-width',b=>b===selected?2.5:1.7);marks.append('title').text(b=>giftMode()&&!revealed?'New book':b.code+' · '+b.title+' · map island '+b.map_island);
  const chosenMarks=layers.append('g').attr('class','chosen-map-marks').selectAll('g').data(chosen.filter(b=>visible.includes(b))).join('g').attr('transform',b=>`translate(${x(b.coord[0])},${y(b.coord[1])})`).attr('pointer-events','none');
  chosenMarks.append('circle').attr('class','chosen-ring').attr('r',14).attr('fill','none').attr('stroke',b=>groups[b.target-1].color).attr('stroke-width',3);
  chosenMarks.append('circle').attr('cx',17).attr('cy',-17).attr('r',10).attr('fill','white').attr('stroke',b=>groups[b.target-1].color).attr('stroke-width',2);
  chosenMarks.append('text').attr('x',17).attr('y',-13).attr('text-anchor','middle').attr('font-size',12).attr('font-weight',700).attr('fill','#172344').text(b=>chosen.indexOf(b)+1);
  if(visible.includes(selected)&&!chosen.includes(selected)){const px=x(selected.coord[0]),py=y(selected.coord[1]);layers.append('rect').attr('x',Math.min(width-42,Math.max(2,px+10))).attr('y',Math.max(2,py-29)).attr('width',36).attr('height',23).attr('rx',5).attr('fill','white').attr('stroke',groups[selected.target-1].color);layers.append('text').attr('x',Math.min(width-24,Math.max(20,px+28))).attr('y',Math.max(18,py-13)).attr('text-anchor','middle').attr('font-size',12).attr('font-weight',700).attr('fill','#172344').text(selected.code)}
 }
 const name=n=>n?`${n} · ${groups[n-1].name}`:'Outside the existing islands';
 function detail(){const b=selected,holder=el('focus-detail');holder.replaceChildren();const add=(tag,text,cls)=>{const e=document.createElement(tag);e.textContent=text;if(cls)e.className=cls;holder.append(e);return e};
  if(b.cover){const img=document.createElement('img');img.src=b.cover;img.alt=b.title+' book cover';img.className='detail-cover';holder.append(img)}add('div',b.code+' · Picked for island '+b.target,'focus-code');add('h3',b.title);add('p',b.author,'focus-author');add('p',b.summary);
  const dl=add('dl','');for(const [k,v]of [['Map island',name(b.map_island)],['Embedding island',name(b.semantic_island)],['Local heat',b.heat.visible?b.heat.average.toFixed(2)+' / 5':'Too little support'],['Estimated rating',b.prediction.toFixed(2)+' / 5']]){const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=k;dd.textContent=v;dl.append(dt,dd)}
  if(b.map_island!==b.semantic_island)add('p','The 2D map and full embedding disagree here. Use the neighbors below to judge the fit.','muted');
  add('h4','Closest existing books');const list=add('ul','');for(const n of b.neighbors){const li=document.createElement('li');li.textContent=n.title+(n.rating!==null?' · L rated '+n.rating+'/5':'')+' · cosine '+n.cosine.toFixed(3);list.append(li)}
  add('h4','Description sources');const sources=add('div','','focus-sources');for(const src of b.sources){const url=new URL(src);if(url.protocol!=='https:')continue;const a=document.createElement('a');a.href=src;a.textContent=url.hostname.replace('www.','');a.target='_blank';a.rel='noreferrer';sources.append(a)}
  add('p','Local heat is an average of nearby original ratings. Estimated rating comes from the full-dimensional model. Neither is a new personal rating.','muted');
 }
 function table(){const tbody=el('focus-table-body'),filter=el('focus-filter').value;tbody.replaceChildren();for(const b of data.books){if(filter==='cross'&&b.target===b.map_island&&b.target===b.semantic_island||['1','2'].includes(filter)&&b.target!==Number(filter))continue;const tr=document.createElement('tr');if(b===selected)tr.className='is-selected';const title=document.createElement('td'),button=document.createElement('button'),author=document.createElement('small');button.textContent=b.code+' · '+b.title;button.onclick=()=>{el(b.target===1?'focus-literary':'focus-memoir').checked=true;choose(b,true)};author.textContent=b.author;title.append(button,author);tr.append(title);for(const value of [String(b.target),String(b.map_island??'Unassigned'),String(b.semantic_island),b.heat.visible?b.heat.average.toFixed(2):'—',b.prediction.toFixed(2)]){const td=document.createElement('td');td.textContent=value;tr.append(td)}tbody.append(tr)}}
 for(const g of groups){const e=document.createElement('div');e.className='island-legend-item';e.style.setProperty('--island-color',g.color);const badge=document.createElement('span');badge.className='island-number';badge.textContent=g.number;e.append(badge,document.createTextNode(g.name));el('focus-legend').append(e)}
 for(const id of ['focus-literary','focus-memoir'])el(id).onchange=draw;

 async function playTaste(){
  revealed=false;el('chosen-covers').replaceChildren();document.body.classList.remove('gift-opened');el('chosen-stop').textContent='Skip tour';
  clearTour();el('gift-reveal').hidden=true;document.body.classList.add('gift-started');zoom=false;draw();
  const run=++tourRun;touring=true;el('chosen-status').hidden=false;el('chosen-stop').hidden=false;
  el('chosen-status').scrollIntoView({behavior:reducedMotion.matches?'instant':'smooth',block:'start'});
  const svg=d3.select('#focus-chart svg'),view=tourView;
  const themes={1:'Families, outsiders, and the lives we remember.',2:'Real lives. Private memories. Finding a way through.',3:'Magic, impossible worlds, and the people caught between them.',4:'Uncanny forces, creeping dread, and the unknown.',5:'Other futures. Big ideas. Very human questions.',6:'Love, connection, and complicated relationships.',7:'Secrets to uncover and mysteries to untangle.',8:'The past, the wider world, and the search for understanding.'};
  try{for(const g of groups){
   if(run!==tourRun)return;
   el('chosen-step').textContent='YOUR STORY WORLDS · '+g.number+' OF '+groups.length;
   el('chosen-caption').textContent=g.name;el('chosen-context').textContent=themes[g.number]||'';
   const pts=g.member_ids.map(i=>view.point({coord:coords[i]})),cx=d3.mean(pts,p=>p[0]),cy=d3.mean(pts,p=>p[1]),w=view.width*.58,h=view.height*.58;
   if(!reducedMotion.matches)await svg.transition('chosen-tour').duration(1300).ease(d3.easeCubicInOut).attr('viewBox',`${cx-w/2} ${cy-h/2} ${w} ${h}`).end();
   if(!reducedMotion.matches)await pause(1700);
  }
  if(run!==tourRun)return;
  if(!reducedMotion.matches)await svg.transition('chosen-tour').duration(1200).attr('viewBox',`0 0 ${view.width} ${view.height}`).end();
  touring=false;el('chosen-stop').hidden=true;el('chosen-step').textContent='YOUR TASTE, MAPPED';el('chosen-caption').textContent='These are your story worlds.';el('chosen-context').textContent='Now for your next chapter…';
  el('gift-reveal').hidden=false;el('gift-reveal').scrollIntoView({behavior:reducedMotion.matches?'instant':'smooth',block:'center'});el('gift-open').focus({preventScroll:true});
  }catch(e){if(run===tourRun)throw e}
 }
 el('gift-start').onclick=()=>playTaste().catch(console.error);
 el('gift-open').onclick=()=>{revealed=true;document.body.classList.add('gift-opened');el('gift-reveal').hidden=true;playChosen().catch(console.error)};
 function explore(){clearTour();el('gift-reveal').hidden=true;document.body.classList.remove('gift-mode');draw()}
 el('gift-explore').onclick=explore;document.querySelector('a[href="#experiment-method"]').onclick=explore;
 el('chosen-play').onclick=()=>playChosen().catch(e=>{clearTour();el('focus-error').hidden=false;el('focus-error').textContent='The animation could not play. Please try again.';console.error(e)});el('chosen-stop').onclick=()=>{stopTour();if(giftMode()&&!revealed){el('gift-reveal').hidden=false;el('chosen-caption').textContent='Your next chapter…';el('chosen-context').textContent='';el('gift-open').focus()}};
 el('focus-zoom').onclick=()=>{zoom=true;draw()};el('focus-reset').onclick=()=>{zoom=false;draw()};el('focus-filter').onchange=table;
 detail();table();new ResizeObserver(()=>{const width=el('focus-chart').clientWidth||760;if(!tourView||Math.abs(tourView.width-width)>1)draw()}).observe(el('focus-chart'));draw();
 if(location.hash==='#results'||location.hash==='#experiment-method'){document.body.classList.remove('gift-mode');draw()}
 }catch(e){document.getElementById('focus-error').hidden=false;document.getElementById('focus-error').textContent='The book experiment could not load. '+e.message;console.error(e)}
})();
