(async()=>{
 try{
 const [base,data]=await Promise.all(['data/leandra.json','data/islands-1-2-40.json'].map(u=>fetch(u).then(r=>{if(!r.ok)throw Error('Could not load the book data.');return r.json()})));
 const el=id=>document.getElementById(id),books=base.books,groups=data.groups,coords=base.island_maps.plus250.tight,fitids=base.density_islands.fit_book_ids;
 const original=fitids.map(id=>books[id]),rated=books.filter(b=>b.kind==='Book'&&b.rating!==null),groupOf=id=>groups.find(g=>g.member_ids.includes(id));
 let selected=data.books.find(b=>b.code==='L8'),zoom=false;
 const shown=()=>data.books.filter(b=>el(b.target===1?'focus-literary':'focus-memoir').checked);
 const lo=[d3.min(fitids,i=>coords[i][0]),d3.min(fitids,i=>coords[i][1])],hi=[d3.max(fitids,i=>coords[i][0]),d3.max(fitids,i=>coords[i][1])],pad=lo.map((v,i)=>(hi[i]-v)*.08);
 const uv=p=>p.map((v,i)=>(i?9/446:9/769)+(v-lo[i]+pad[i])/(hi[i]-lo[i]+2*pad[i])*(1-18/(i?446:769)));
 const radius=.06,ratedPoints=rated.map(b=>({...b,uv:uv(coords[b.id])}));
 // Original default heat filter, evaluated against the same fixed plot space.
 const omitted=new Set();
 for(const b of ratedPoints){const near=ratedPoints.filter(n=>n.id!==b.id).map(n=>({...n,d:(n.uv[0]-b.uv[0])**2+(n.uv[1]-b.uv[1])**2})).sort((a,b)=>a.d-b.d).slice(0,7);if(near.length<7||near[6].d>(2*radius)**2)continue;const median=d3.median(near,n=>n.rating),mad=d3.median(near,n=>Math.abs(n.rating-median)),gap=Math.abs(b.rating-median);if(near.filter(n=>Math.abs(n.rating-median)<=.5).length>=6&&gap>=1.5&&gap/Math.max(.5,1.4826*mad)>=3)omitted.add(b.id)}
 const heatPoints=ratedPoints.filter(b=>!omitted.has(b.id));
 const heatAt=p=>{const q=uv(p);let nearest=null,dist=Infinity;for(const b of heatPoints){const d=(q[0]-b.uv[0])**2+(q[1]-b.uv[1])**2;if(d<dist){dist=d;nearest=b}}const group=groupOf(nearest.id)?.number??'noise'+nearest.id;let sum=0,total=0;for(const b of heatPoints){if((groupOf(b.id)?.number??'noise'+b.id)!==group)continue;const d=(q[0]-b.uv[0])**2+(q[1]-b.uv[1])**2;if(d>9*radius**2)continue;const w=Math.exp(-d/(2*radius**2));sum+=w*b.rating;total+=w}return {mean:total?sum/total:3,weight:total}};
 function choose(b,scroll=false){selected=b;detail();table();draw();if(scroll){el('focus-detail').setAttribute('tabindex','-1');el('focus-detail').focus({preventScroll:true});el('focus-detail').scrollIntoView({behavior:'smooth',block:'nearest'})}}
 function draw(){
  const holder=el('focus-chart'),width=holder.clientWidth||760,height=width<500?460:500;holder.replaceChildren();const visible=shown();
  let xd=[lo[0]-pad[0],hi[0]+pad[0]],yd=[lo[1]-pad[1],hi[1]+pad[1]];
  if(zoom&&visible.length){const xx=d3.extent(visible,b=>b.coord[0]),yy=d3.extent(visible,b=>b.coord[1]),px=Math.max(.6,(xx[1]-xx[0])*.2),py=Math.max(.6,(yy[1]-yy[0])*.2);xd=[xx[0]-px,xx[1]+px];yd=[yy[0]-py,yy[1]+py]}
  const x=d3.scaleLinear().domain(xd).range([20,width-20]),y=d3.scaleLinear().domain(yd).range([height-20,20]);
  const svg=d3.select(holder).append('svg').attr('class','focus-plot').attr('viewBox',`0 0 ${width} ${height}`).attr('role','img').attr('aria-label','Forty new books projected onto the original fixed atlas. Literary picks are pink circles; memoir picks are gold circles.');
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
  const marks=layers.append('g').selectAll('g').data([...visible.filter(b=>b!==selected),...visible.filter(b=>b===selected)]).join('g').attr('class','focus-new-mark').attr('transform',b=>`translate(${x(b.coord[0])},${y(b.coord[1])})`).attr('role','button').attr('tabindex',0).attr('aria-label',b=>b.code+': '+b.title).attr('aria-pressed',b=>String(b===selected)).on('click',(e,b)=>choose(b)).on('keydown',(e,b)=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();choose(b)}});
  marks.append('circle').attr('r',b=>b===selected?8:5.5).attr('fill',b=>groups[b.target-1].color).attr('stroke',b=>b===selected?'#172344':'white').attr('stroke-width',b=>b===selected?2.5:1.7);marks.append('title').text(b=>b.code+' · '+b.title+' · map island '+b.map_island);
  if(visible.includes(selected)){const px=x(selected.coord[0]),py=y(selected.coord[1]);layers.append('rect').attr('x',Math.min(width-42,Math.max(2,px+10))).attr('y',Math.max(2,py-29)).attr('width',36).attr('height',23).attr('rx',5).attr('fill','white').attr('stroke',groups[selected.target-1].color);layers.append('text').attr('x',Math.min(width-24,Math.max(20,px+28))).attr('y',Math.max(18,py-13)).attr('text-anchor','middle').attr('font-size',12).attr('font-weight',700).attr('fill','#172344').text(selected.code)}
 }
 const name=n=>n?`${n} · ${groups[n-1].name}`:'Outside the existing islands';
 function detail(){const b=selected,holder=el('focus-detail');holder.replaceChildren();const add=(tag,text,cls)=>{const e=document.createElement(tag);e.textContent=text;if(cls)e.className=cls;holder.append(e);return e};
  add('div',b.code+' · Picked for island '+b.target,'focus-code');add('h3',b.title);add('p',b.author,'focus-author');add('p',b.summary);
  const dl=add('dl','');for(const [k,v]of [['Map island',name(b.map_island)],['Embedding island',name(b.semantic_island)],['Local heat',b.heat.visible?b.heat.average.toFixed(2)+' / 5':'Too little support'],['Estimated rating',b.prediction.toFixed(2)+' / 5']]){const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=k;dd.textContent=v;dl.append(dt,dd)}
  if(b.map_island!==b.semantic_island)add('p','The 2D map and full embedding disagree here. Use the neighbors below to judge the fit.','muted');
  add('h4','Closest existing books');const list=add('ul','');for(const n of b.neighbors){const li=document.createElement('li');li.textContent=n.title+(n.rating!==null?' · L rated '+n.rating+'/5':'')+' · cosine '+n.cosine.toFixed(3);list.append(li)}
  add('h4','Description sources');const sources=add('div','','focus-sources');for(const src of b.sources){const url=new URL(src);if(url.protocol!=='https:')continue;const a=document.createElement('a');a.href=src;a.textContent=url.hostname.replace('www.','');a.target='_blank';a.rel='noreferrer';sources.append(a)}
  add('p','Local heat is an average of nearby original ratings. Estimated rating comes from the full-dimensional model. Neither is a new personal rating.','muted');
 }
 function table(){const tbody=el('focus-table-body'),filter=el('focus-filter').value;tbody.replaceChildren();for(const b of data.books){if(filter==='cross'&&b.target===b.map_island&&b.target===b.semantic_island||['1','2'].includes(filter)&&b.target!==Number(filter))continue;const tr=document.createElement('tr');if(b===selected)tr.className='is-selected';const title=document.createElement('td'),button=document.createElement('button'),author=document.createElement('small');button.textContent=b.code+' · '+b.title;button.onclick=()=>{el(b.target===1?'focus-literary':'focus-memoir').checked=true;choose(b,true)};author.textContent=b.author;title.append(button,author);tr.append(title);for(const value of [String(b.target),String(b.map_island??'Unassigned'),String(b.semantic_island),b.heat.visible?b.heat.average.toFixed(2):'—',b.prediction.toFixed(2)]){const td=document.createElement('td');td.textContent=value;tr.append(td)}tbody.append(tr)}}
 for(const g of groups){const e=document.createElement('div');e.className='island-legend-item';e.style.setProperty('--island-color',g.color);const badge=document.createElement('span');badge.className='island-number';badge.textContent=g.number;e.append(badge,document.createTextNode(g.name));el('focus-legend').append(e)}
 for(const id of ['focus-literary','focus-memoir'])el(id).onchange=draw;
 el('focus-zoom').onclick=()=>{zoom=true;draw()};el('focus-reset').onclick=()=>{zoom=false;draw()};el('focus-filter').onchange=table;
 detail();table();new ResizeObserver(draw).observe(el('focus-chart'));draw();
 }catch(e){document.getElementById('focus-error').hidden=false;document.getElementById('focus-error').textContent='The book experiment could not load. '+e.message;console.error(e)}
})();
