
(async()=>{
 const payload=await fetch('data/leandra.json').then(r=>r.json()); window.lsPrefsData=payload;
 const root=document.getElementById('book-embedding-map');
 const books=payload.books, metrics=payload.metrics;
 const el=id=>root.querySelector('#'+id);
 const labels=['Personal 4.5–5','Personal 4–4.25','Personal 3–3.5','Personal 0.5–2.5','Wishlist','Candidate','Rating hidden'];
 const colors=['var(--viz-series-1)','var(--viz-series-2)','var(--viz-series-3)','var(--viz-series-4)','var(--foreground)','var(--viz-series-5)','var(--muted-foreground)'];
 const cat=b=>b.status==='Wishlist'?4:b.status==='Candidate'?5:b.rating==null?6:b.rating>=4.5?0:b.rating>=4?1:b.rating>=3?2:3;
 const shape=b=>b.kind==='Film / TV'?d3.symbolSquare:b.status==='Wishlist'?d3.symbolDiamond:b.status==='Candidate'?d3.symbolTriangle:b.rating==null?d3.symbolCross:d3.symbolCircle;
 const active=new Set(labels.map((_,i)=>i).filter(i=>i!==5)); let selected=books.find(b=>b.title==='Geek Love').id;
 let projection='islands',space=payload.default_space,shift=6,currentTop=new Set();
 let tourMode=false,tourSnapshot=null,activeIsland=null,blendReferences=true;
 const isTourBook=b=>b.kind==='Book'&&Boolean(b.cohort);
 const isOwned=b=>b.kind==='Book'&&(b.status==='Read'||b.status==='Wishlist');
 const inTour=b=>isTourBook(b)||(el('bm-owned').checked&&isOwned(b));
 const mapGroups=()=>tourMode?(payload.density_islands?.views[el('bm-tight').value]?.groups||payload.islands.groups):payload.islands.groups;
 const coord=b=>projection==='islands'?payload.island_maps[el('bm-reference').value][el('bm-tight').value][b.id]:b.spaces[space][projection];
 const queryCoord=i=>projection==='islands'?payload.island_queries[el('bm-reference').value][el('bm-tight').value][i]:payload.queries[i].spaces[space].pca;
 const poolVisible=b=>b.id<414||el('bm-reference').value==='plus250'||el('bm-reference').value==='plus50'&&b.id<464;
 const islandGroup=b=>mapGroups().find(g=>g.member_ids.includes(b.id));
 const isVisible=b=>tourMode?inTour(b):(projection!=='islands'||poolVisible(b)||b.id===selected)&&(active.has(cat(b))||b.id===selected)&&(b.kind!=='Film / TV'||el('bm-movies').checked||b.id===selected);
 function findHeatOutliers(points,radius){
   const excluded=new Set();
   const median=values=>{const a=[...values].sort((x,y)=>x-y),m=Math.floor(a.length/2);return a.length%2?a[m]:(a[m-1]+a[m])/2};
   for(const p of points){
     const neighbors=points.filter(n=>n.id!==p.id&&n.kind===p.kind).map(n=>({...n,distance:(n.u-p.u)**2+(n.v-p.v)**2})).sort((a,b)=>a.distance-b.distance).slice(0,7);
     if(neighbors.length<7||neighbors[6].distance>(2*radius)**2)continue;
     const center=median(neighbors.map(n=>n.rating)),mad=median(neighbors.map(n=>Math.abs(n.rating-center)));
     const gap=Math.abs(p.rating-center),scale=Math.max(.5,1.4826*mad);
     const consensus=neighbors.filter(n=>Math.abs(n.rating-center)<=.5).length;
     if(consensus>=6&&gap>=1.5&&gap/scale>=3)excluded.add(p.id);
   }
   return excluded;
 }
 if(payload.embedding_trials){const group=document.createElement('optgroup');group.label='Description embeddings';Object.entries(payload.embedding_trials).forEach(([key,value])=>{const option=document.createElement('option');option.value=key;option.textContent=value.label;group.append(option)});el('bm-space').prepend(group)}
 function syncCandidateControl(){const on=active.has(5);el('bm-candidates').disabled=tourMode;el('bm-candidates').setAttribute('aria-pressed',String(tourMode||on));el('bm-candidates').textContent=tourMode?'250 genre books shown':on?'Hide candidate books':'Show candidate books';const legend=el('bm-legend').querySelectorAll('button')[5];if(legend)legend.setAttribute('aria-pressed',String(on))}
 function syncBlendControl(){
  el('bm-unblend').hidden=!tourMode;el('bm-unblend').textContent=blendReferences?'Unblend discovery books':'Blend discovery books';el('bm-unblend').setAttribute('aria-pressed',String(!blendReferences));
  el('bm-reference-key').replaceChildren();const symbol=document.createElement('b');symbol.textContent=blendReferences?'≈':'●';el('bm-reference-key').append(symbol,document.createTextNode(blendReferences?'Discovery background':'250 discovery books'));
  el('bm-book').disabled=tourMode&&blendReferences&&!el('bm-owned').checked;
  for(const option of el('bm-book').options){const b=books[Number(option.value)];option.disabled=tourMode&&(!inTour(b)||blendReferences&&!isOwned(b))}
 }
 el('bm-unblend').addEventListener('click',()=>{blendReferences=!blendReferences;if(blendReferences&&!isOwned(books[selected]))selected=books.find(b=>b.title==='Geek Love').id;if(!blendReferences&&tourMode&&!inTour(books[selected]))selected=books.find(isTourBook).id;syncBlendControl();inspect(selected)});
 function setTourMode(on){
  if(on===tourMode)return;
  if(on){tourSnapshot={projection,space,selected,reference:el('bm-reference').value,movies:el('bm-movies').checked,heat:el('bm-heat').checked};tourMode=true;blendReferences=true;projection='islands';space='encoder_nomic_original';selected=isOwned(books[tourSnapshot.selected])?tourSnapshot.selected:books.find(b=>b.title==='Geek Love').id;el('bm-reference').value='plus250';el('bm-movies').checked=false;el('bm-heat').checked=true}
  else{tourMode=false;projection=tourSnapshot.projection;space=tourSnapshot.space;selected=tourSnapshot.selected;el('bm-reference').value=tourSnapshot.reference;el('bm-movies').checked=tourSnapshot.movies;el('bm-heat').checked=tourSnapshot.heat;tourSnapshot=null}
  activeIsland=null;el('bm-projection').value=projection;el('bm-space').value=space;el('bm-reference').disabled=tourMode;el('bm-movies').disabled=tourMode;el('bm-heat-legend').hidden=!el('bm-heat').checked;el('bm-legend').hidden=tourMode;el('bm-owned-label').hidden=!tourMode;el('bm-shape-key').hidden=!tourMode;el('bm-scope-shelf').setAttribute('aria-pressed',String(!on));el('bm-scope-tour').setAttribute('aria-pressed',String(on));
  for(const option of el('bm-book').options)option.disabled=tourMode&&!inTour(books[Number(option.value)]);
  syncBlendControl();syncCandidateControl();rank();inspect(selected)
 }
 el('bm-scope-shelf').addEventListener('click',()=>setTourMode(false));el('bm-scope-tour').addEventListener('click',()=>setTourMode(true));el('bm-clear-island').addEventListener('click',()=>{activeIsland=null;draw()});
 el('bm-candidates').addEventListener('click',()=>{active.has(5)?active.delete(5):active.add(5);syncCandidateControl();draw()});
 el('bm-projection').value=projection;el('bm-space').value=space; el('bm-quality').checked=false; el('bm-movies').checked=false; el('bm-heat-source').value='books'; el('bm-bandwidth').value='6'; el('bm-bandwidth-value').textContent='6%';
 const tip=document.createElement('div');tip.className='tooltip bm-tip';tip.setAttribute('role','tooltip');tip.hidden=true;root.append(tip);
 labels.forEach((name,i)=>{
   const button=document.createElement('button');button.type='button';button.setAttribute('aria-pressed',String(active.has(i)));
   const sw=document.createElement('span');sw.className='bm-swatch';sw.style.background=colors[i];if(i===4)sw.style.background='transparent';if(i===4)sw.style.outline='1px solid var(--foreground)';
   button.append(sw,document.createTextNode(name));button.addEventListener('click',()=>{active.has(i)?active.delete(i):active.add(i);button.setAttribute('aria-pressed',String(active.has(i)));syncCandidateControl();draw()});el('bm-legend').append(button);
 });
 [...books].sort((a,b)=>a.title.localeCompare(b.title)).forEach(b=>{const o=document.createElement('option');o.value=b.id;o.textContent=b.title+' · '+b.kind+' · '+(b.rating!=null?b.rating+'/5':b.status==='Read'?'rating hidden':b.status);el('bm-book').append(o)});
 function inspect(id){if(tourMode&&(!inTour(books[id])&&!isOwned(books[id])||blendReferences&&!isOwned(books[id])))setTourMode(false);selected=id;el('bm-book').value=id;const b=books[id];const panel=el('bm-detail');panel.replaceChildren();
   const title=document.createElement('strong');title.textContent=b.title+' — '+b.author;panel.append(title);
   const meta=document.createElement('div');meta.className='text-small';meta.textContent=b.genre+' · '+(b.rating!=null?'personal rating '+b.rating+'/5':b.status==='Read'?'personal rating not visible':b.status)+(b.title_tentative?' · tentative title':'');panel.append(meta);
   const summaryLabel=document.createElement('b');summaryLabel.className='summary-label';summaryLabel.textContent='Summary';panel.append(summaryLabel);const desc=document.createElement('div');desc.className='text-small';desc.textContent=b.summary||b.profile;panel.append(desc);
   for(const [label,key] of [['Common praises','praises'],['Common criticisms','criticisms']]){if(b[key]){const line=document.createElement('div');line.className='reception-line '+key;const heading=document.createElement('b');heading.textContent=label;const text=document.createElement('span');text.textContent=b[key];line.append(heading,text);panel.append(line)}}
   if(b.reception_sources?.length){const refs=document.createElement('details');refs.className='source-details';const summary=document.createElement('summary');summary.textContent=b.cohort?'Story sources':'Review sources';refs.append(summary);b.reception_sources.forEach(url=>{try{const domain=new URL(url);if(domain.protocol!=='https:'&&domain.protocol!=='http:')return;const a=document.createElement('a');a.href=url;a.textContent=domain.hostname.replace('www.','');a.target='_blank';a.rel='noreferrer';refs.append(a)}catch{}});panel.append(refs)}
   if(b.selection_basis){const basis=document.createElement('div');basis.className='text-small';basis.textContent='On the genre tour: '+b.selection_basis;panel.append(basis)}
   const near=document.createElement('div');near.className='text-small';const nn=b.neighbors_by_space[space].slice(0,4);near.textContent='Nearby stories: '+nn.map(n=>books[n.id].title+' ['+books[n.id].kind+'] ('+books[n.id].rating+'/5; distance '+n.distance.toFixed(2)+')').join(' · ');panel.append(near);draw();
 }
 function rank(){const query=payload.queries[shift];el('bm-shift-value').textContent=query.strength.toFixed(2);
   let candidates=books.filter(b=>b.status==='Candidate');const pool=el('bm-pool').value;if(pool!=='all')candidates=candidates.filter(b=>pool==='original'?!b.cohort:b.cohort===pool);el('pool-note').textContent='Nearest '+Math.min(50,candidates.length)+' of '+candidates.length+' books';if(el('bm-quality').checked)candidates=candidates.filter(b=>b.public_rating!=null&&b.public_rating>=4.2);
   const distances=query.spaces[space].distances;
   candidates.sort((a,b)=>distances[a.id]-distances[b.id]);const top=candidates.slice(0,50);currentTop=new Set(top.map(b=>b.id));
   el('bm-ranking').replaceChildren();top.forEach(b=>{const tr=document.createElement('tr'),name=document.createElement('td'),button=document.createElement('button');button.type='button';button.className='btn btn-ghost';button.textContent=b.title;button.addEventListener('click',()=>inspect(b.id));name.append(button);
    const score=document.createElement('td');score.className='tabular-nums';score.textContent=distances[b.id].toFixed(3);
    const estimate=document.createElement('td');estimate.className='tabular-nums';estimate.textContent='~'+(el('bm-score-mode').value==='tuned'?payload.rating_head.candidate_scores[b.id]:(payload.embedding_trials?.[space]?.candidate_scores||payload.semantic_screen.candidate_scores)[el('bm-score-mode').value][b.id]).toFixed(2);
    const rating=document.createElement('td');rating.className='tabular-nums';rating.textContent=b.public_rating==null?'—':b.public_rating.toFixed(2);tr.append(name,score,estimate,rating);el('bm-ranking').append(tr)});draw();
 }
 function draw(){document.getElementById('active-model').textContent=payload.embedding_trials?.[space]?.label||el('bm-space').selectedOptions[0].textContent;const holder=el('bm-chart'),width=holder.clientWidth||700,height=tourMode?(width<450?540:520):(width<450?430:470);holder.replaceChildren();
   const margin={left:64,right:20,top:20,bottom:54};const left=margin.left,right=width-margin.right,top=margin.top,bottom=height-margin.bottom;
   const all=books.filter(isVisible).map(coord);if(!tourMode&&(projection==='pca'||projection==='islands'))all.push(...payload.queries.map((q,i)=>queryCoord(i)));
   const heatSource=el('bm-heat-source').value;
   const heatBooks=books.filter(b=>b.rating!=null&&(heatSource==='both'||(heatSource==='screen'?b.kind==='Film / TV':b.kind==='Book')));
   if(el('bm-heat').checked)all.push(...heatBooks.map(coord));
   const ex=d3.extent(all,d=>d[0]),ey=d3.extent(all,d=>d[1]);const dx=(ex[1]-ex[0])*.08,dy=(ey[1]-ey[0])*.08;
   const x=d3.scaleLinear().domain([ex[0]-dx,ex[1]+dx]).range([left+9,right-9]);const y=d3.scaleLinear().domain([ey[0]-dy,ey[1]+dy]).range([bottom-9,top+9]);
   const svg=d3.select(holder).append('svg').attr('class','bm-plot').attr('viewBox',`0 0 ${width} ${height}`).attr('role','img').attr('aria-label',`Map of ${books.filter(b=>b.kind==='Book').length} books and ${payload.mapped_screen_count} screen titles. Circles are read books; squares are screen titles; hollow diamonds are wishlist books; triangles are candidates.`);
   svg.attr('data-references-blended',String(tourMode&&blendReferences));svg.append('title').text('Original semantic and rating-trained distances projected into two dimensions');
   svg.append('rect').attr('data-chart-frame','').attr('x',left).attr('y',top).attr('width',right-left).attr('height',bottom-top).attr('fill',projection==='islands'?'#f3faff':'none').attr('stroke','var(--border)');
   const heatEnabled=el('bm-heat').checked,bandwidth=Number(el('bm-bandwidth').value)/100;
   const ratedAll=heatBooks.map(b=>({id:b.id,kind:b.kind,u:(x(coord(b)[0])-left)/(right-left),v:(y(coord(b)[1])-top)/(bottom-top),rating:b.rating}));
   const omitted=heatEnabled&&el('bm-outliers').checked?findHeatOutliers(ratedAll,bandwidth):new Set();
   const rated=ratedAll.filter(b=>!omitted.has(b.id));
   el('bm-outlier-note').textContent=heatEnabled?omitted.size+' local outliers filtered · '+rated.length+' ratings in the heatmap':'';
   const groupCenters=new Map();if(projection==='islands')for(const g of mapGroups()){const members=rated.filter(b=>g.member_ids.includes(b.id));if(members.length)groupCenters.set(g.id,members)}if(projection==='islands')for(const b of rated)if(!islandGroup(books[b.id]))groupCenters.set('noise'+b.id,[b]);
   const heatAt=(u,v)=>{let sum=0,total=0,near=0;let local=rated;if(projection==='islands'&&groupCenters.size){let closest=null,d=Infinity;for(const [gid,members]of groupCenters)for(const b of members){const v2=(u-b.u)**2+(v-b.v)**2;if(v2<d){d=v2;closest=gid}}if(closest!==null)local=groupCenters.get(closest)}for(const b of local){const distance2=(u-b.u)**2+(v-b.v)**2;if(distance2>9*bandwidth*bandwidth)continue;const weight=Math.exp(-distance2/(2*bandwidth*bandwidth));sum+=weight*b.rating;total+=weight;if(distance2<=bandwidth*bandwidth)near++}return {mean:total>0?sum/total:null,weight:total,near}};
   if(heatEnabled){
     svg.append('defs').append('clipPath').attr('id','bm-heat-clip').append('rect').attr('x',left).attr('y',top).attr('width',right-left).attr('height',bottom-top);
     const cells=[],nx=60,ny=42;
     for(let iy=0;iy<ny;iy++)for(let ix=0;ix<nx;ix++){
       const value=heatAt((ix+.5)/nx,(iy+.5)/ny);if(value.weight<.6)continue;
       const normalizedContrast=Math.min(1,Math.abs(value.mean-3)/(value.mean>=3?2:2.5));const mix=100*Math.pow(normalizedContrast,.45),tone=value.mean>=3?'#ef4934':'#2855e8';
       cells.push({x:left+ix*(right-left)/nx,y:top+iy*(bottom-top)/ny,fill:`color-mix(in srgb, var(--background) ${100-mix}%, ${tone} ${mix}%)`,opacity:(tourMode?.95:.85)*Math.sqrt(Math.min(1,(value.weight-.6)/1.2)),...value});
     }
     svg.append('g').attr('class','bm-heat-layer').attr('aria-label',`Gaussian weighted local averages of ${rated.length} observed ${heatSource} scores`).attr('data-rating-count',rated.length).attr('data-original-rating-count',ratedAll.length).attr('data-outlier-count',omitted.size).attr('clip-path','url(#bm-heat-clip)').append('g').style('filter','blur(4px)').selectAll('rect').data(cells).join('rect').attr('x',d=>d.x).attr('y',d=>d.y).attr('width',(right-left)/nx+.1).attr('height',(bottom-top)/ny+.1).attr('fill',d=>d.fill).attr('opacity',d=>d.opacity).attr('data-average',d=>d.mean.toFixed(4)).attr('data-support',d=>d.weight.toFixed(4));
   }
   svg.append('g').attr('class','bm-axis').attr('transform',`translate(0,${bottom})`).call(d3.axisBottom(x).ticks(width<450?3:5).tickSizeOuter(0));
   svg.append('g').attr('class','bm-axis').attr('transform',`translate(${left},0)`).call(d3.axisLeft(y).ticks(4).tickSizeOuter(0));
   svg.append('text').attr('class','axis-title').attr('data-axis','x').attr('x',(left+right)/2).attr('y',height-8).attr('text-anchor','middle').text(projection==='pca'?'Story dimension 1':'Story dimension 1');
   svg.append('text').attr('class','axis-title').attr('data-axis','y').attr('transform',`translate(15,${(top+bottom)/2}) rotate(-90)`).attr('text-anchor','middle').text(projection==='pca'?'Story dimension 2':'Story dimension 2');
   const visible=books.filter(isVisible);
   visible.sort((a,b)=>(tourMode?Number(isOwned(a))-Number(isOwned(b)):0)||Number(a.id===selected)-Number(b.id===selected));
   const interactiveBooks=visible.filter(b=>!tourMode||!blendReferences||isOwned(b));
   const labelSpecs=[];
   if(tourMode&&blendReferences){const cloud=svg.append('g').attr('class','reference-blend').attr('data-book-count',visible.filter(b=>!isOwned(b)).length).attr('pointer-events','none');svg.append('defs').append('clipPath').attr('id','bm-cloud-clip').append('rect').attr('x',left).attr('y',top).attr('width',right-left).attr('height',bottom-top);cloud.attr('clip-path','url(#bm-cloud-clip)');for(const [key,refs] of d3.group(visible.filter(b=>!isOwned(b)),b=>islandGroup(b)?.id??null)){const g=key==null?null:mapGroups().find(g=>g.id===key);const density=d3.contourDensity().x(b=>x(coord(b)[0])).y(b=>y(coord(b)[1])).size([width,height]).bandwidth(width<450?11:14).thresholds(4)(refs);cloud.append('g').attr('data-island',key??'unassigned').attr('opacity',activeIsland!==null&&key!==activeIsland?.18:1).selectAll('path').data(density).join('path').attr('d',d3.geoPath()).attr('fill',heatEnabled?'#9aa7b9':g?.color||'#9aa7b9').attr('opacity',(_,i)=>heatEnabled?.035+i*.012:.13+i*.035)}}
   svg.append('g').attr('class','bm-book-marks').selectAll('path').data(interactiveBooks).join('path').attr('d',b=>d3.symbol().type(tourMode?(isOwned(b)?b.status==='Wishlist'?d3.symbolDiamond:d3.symbolStar:d3.symbolCircle):shape(b)).size(b.id===selected?180:tourMode?(isOwned(b)?b.status==='Wishlist'?120:155:55):currentTop.has(b.id)?100:b.status==='Candidate'?45:b.kind==='Film / TV'?45:75)()).attr('transform',b=>`translate(${x(coord(b)[0])},${y(coord(b)[1])})`).attr('fill',b=>tourMode?(b.status==='Wishlist'?'none':islandGroup(b)?.color||'#9aa7b9'):b.status==='Wishlist'?'none':colors[cat(b)]).attr('data-island',b=>islandGroup(b)?.id??'unassigned').attr('data-ownership',b=>isOwned(b)?b.status==='Wishlist'?'wishlist':'rated':'reference').attr('stroke',b=>b.id===selected||omitted.has(b.id)||tourMode&&isOwned(b)?'var(--foreground)':b.status==='Wishlist'?'var(--foreground)':'none').attr('stroke-width',b=>b.id===selected?2:tourMode&&isOwned(b)?1.4:omitted.has(b.id)?1.5:1).attr('stroke-dasharray',b=>omitted.has(b.id)?'2,2':null).attr('data-heat-outlier',b=>String(omitted.has(b.id))).style('filter',b=>tourMode&&isOwned(b)?'drop-shadow(0 0 2px white)':'none').attr('opacity',b=>activeIsland!==null&&islandGroup(b)?.id!==activeIsland ? .18 : tourMode ? .9 :b.status==='Candidate'&&!currentTop.has(b.id)?.45:b.kind==='Film / TV'?.6:.9);
   if(!tourMode&&(projection==='pca'||projection==='islands')){
    const q=queryCoord(shift),base=queryCoord(0);
    svg.append('line').attr('x1',x(base[0])).attr('y1',y(base[1])).attr('x2',x(q[0])).attr('y2',y(q[1])).attr('stroke','var(--foreground)').attr('stroke-width',1.5);
    svg.append('path').attr('d',d3.symbol().type(d3.symbolStar).size(180)()).attr('transform',`translate(${x(q[0])},${y(q[1])})`).attr('fill','var(--foreground)');
   }
   if(projection==='islands'&&el('bm-island-names').checked){
    const used=[];const outlines=svg.append('g').attr('class','island-shores').attr('pointer-events','none');
    for(const g of mapGroups()){const pts=visible.filter(b=>g.member_ids.includes(b.id)).map(b=>[x(coord(b)[0]),y(coord(b)[1])]);if(pts.length<(tourMode?1:3))continue;
      const hull=d3.polygonHull(pts)||pts;const center=hull.length>=3?d3.polygonCentroid(hull):[d3.mean(pts,p=>p[0]),d3.mean(pts,p=>p[1])];const expanded=hull.map(pt=>{const dx=pt[0]-center[0],dy=pt[1]-center[1],r=Math.hypot(dx,dy)||1;return[pt[0]+dx/r*8,pt[1]+dy/r*8]});
      let shore=d3.line().curve(d3.curveCatmullRomClosed.alpha(.5))(expanded);
      if(tourMode){
       const cell=3,nx=Math.ceil((right-left)/cell),ny=Math.ceil((bottom-top)/cell),values=new Float32Array(nx*ny),eps=payload.density_islands.views[el('bm-tight').value].parameters.eps;
       const radius=Math.max(8,Math.min(24,.55*eps*Math.min(Math.abs(x(1)-x(0)),Math.abs(y(1)-y(0)))));
       for(const [px,py] of pts){const minx=Math.max(0,Math.floor((px-left-radius)/cell)),maxx=Math.min(nx-1,Math.ceil((px-left+radius)/cell)),miny=Math.max(0,Math.floor((py-top-radius)/cell)),maxy=Math.min(ny-1,Math.ceil((py-top+radius)/cell));for(let iy=miny;iy<=maxy;iy++)for(let ix=minx;ix<=maxx;ix++)if((left+(ix+.5)*cell-px)**2+(top+(iy+.5)*cell-py)**2<=radius**2)values[iy*nx+ix]=1}
       const contour=d3.contours().size([nx,ny]).thresholds([.5])(values)[0];shore=d3.geoPath(d3.geoIdentity().scale(cell).translate([left,top]))(contour);
      }
      outlines.append('path').attr('d',shore).attr('fill','none').attr('stroke',g.color||'#6878ba').attr('stroke-opacity',activeIsland===g.id?1:activeIsland!==null?.2:.5).attr('stroke-width',activeIsland===g.id?3:1.5);
      const memberBooks=visible.filter(b=>g.member_ids.includes(b.id)),refs=memberBooks.filter(b=>!isOwned(b)),anchorCandidates=refs.length?refs:memberBooks;
      const anchor=anchorCandidates.map(b=>[x(coord(b)[0]),y(coord(b)[1])]).sort((a,b)=>((a[0]-center[0])**2+(a[1]-center[1])**2)-((b[0]-center[0])**2+(b[1]-center[1])**2))[0];
      labelSpecs.push({g,anchor,number:mapGroups().findIndex(v=>v.id===g.id)+1});
    }
   }
   svg.select('.bm-book-marks').raise();
   const overlay=svg.append('rect').attr('data-chart-hit','').attr('x',left).attr('y',top).attr('width',right-left).attr('height',bottom-top).attr('fill','transparent');
   const nearest=e=>{const [mx,my]=d3.pointer(e,svg.node());const distance=b=>(x(coord(b)[0])-mx)**2+(y(coord(b)[1])-my)**2;const owned=tourMode?interactiveBooks.filter(isOwned).map(b=>({b,d:distance(b)})).sort((a,b)=>a.d-b.d)[0]:null;if(owned&&owned.d<400)return owned.b;let best=null,dist=Infinity;interactiveBooks.forEach(b=>{const dd=distance(b);if(dd<dist){dist=dd;best=b}});return dist<(tourMode?400:1600)?best:null};
   overlay.on('pointermove',e=>{const b=nearest(e),[mx,my]=d3.pointer(e,svg.node()),h=heatAt((mx-left)/(right-left),(my-top)/(bottom-top));if(!b&&(!heatEnabled||h.weight<.6)){tip.hidden=true;return}tip.textContent=(b?b.title+' · '+(b.rating==null?b.status:b.rating+'/5')+(tourMode?' · '+(islandGroup(b)?.name||'Outside DBSCAN groups'):''):'')+(heatEnabled&&h.weight>=.6?(b?' | ':'')+'Local average '+h.mean.toFixed(2)+'/5 · '+h.near+' rated titles nearby':'');const rr=root.getBoundingClientRect();tip.style.left=Math.max(0,Math.min(e.clientX-rr.left+10,width-270))+'px';tip.style.top=(e.clientY-rr.top+15)+'px';tip.hidden=false}).on('pointerleave',()=>tip.hidden=true).on('click',e=>{const b=nearest(e),[mx,my]=d3.pointer(e,svg.node()),h=heatAt((mx-left)/(right-left),(my-top)/(bottom-top));el('bm-area-rating').textContent=heatEnabled?(h.weight>=.6?'Selected area: local average '+h.mean.toFixed(2)+'/5 · '+h.near+' rated titles nearby':'Selected area: insufficient nearby ratings'):'';if(b)inspect(b.id);tip.hidden=true});
   const mapLegend=el('island-map-legend');mapLegend.replaceChildren();mapLegend.hidden=!labelSpecs.length;
   if(labelSpecs.length){
    const placed=[],pointPositions=interactiveBooks.map(b=>[x(coord(b)[0]),y(coord(b)[1])]),markers=svg.append('g').attr('class','island-markers');let namePopup=null;
    for(const {g,anchor,number} of labelSpecs){
     let best=anchor,bestScore=Infinity;
     for(let dy=-48;dy<=48;dy+=12)for(let dx=-48;dx<=48;dx+=12){const px=anchor[0]+dx,py=anchor[1]+dy;if(px<left+16||px>right-16||py<top+16||py>bottom-16)continue;let score=dx*dx+dy*dy;for(const p of pointPositions)if(Math.hypot(px-p[0],py-p[1])<26)score+=12000;for(const p of placed)if(Math.hypot(px-p[0],py-p[1])<38)score+=24000;if(score<bestScore){bestScore=score;best=[px,py]}}
     placed.push(best);
     const highlight=()=>{activeIsland=activeIsland===g.id?null:g.id;draw()};
     const marker=markers.append('g').attr('class','island-marker').attr('data-island',g.id).attr('role','button').attr('tabindex',0).attr('aria-label','Island '+number+': '+g.name).attr('aria-pressed',String(activeIsland===g.id)).attr('aria-expanded',String(activeIsland===g.id)).attr('transform',`translate(${best[0]},${best[1]})`).on('click',highlight).on('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();highlight();svg.selectAll('.island-marker').filter(function(){return this.getAttribute('data-island')===String(g.id)}).node()?.focus()}else if(e.key==='Escape'){activeIsland=null;draw()}});
     marker.append('title').text(number+'. '+g.name);marker.append('circle').attr('r',14).attr('fill','white').attr('stroke',g.color).attr('stroke-width',activeIsland===g.id?3:2);marker.append('text').attr('y',5).attr('text-anchor','middle').attr('fill',g.color).attr('font-size',14).attr('font-weight',750).text(number);
     if(activeIsland===g.id)namePopup={g,position:best};
     const item=document.createElement('button');item.className='island-legend-item';item.style.setProperty('--island-color',g.color);item.setAttribute('aria-pressed',String(activeIsland===g.id));const badge=document.createElement('span');badge.className='island-number';badge.textContent=number;item.append(badge,document.createTextNode(g.name));item.onclick=highlight;mapLegend.append(item);
    }
    if(namePopup){
     const {g,position}=namePopup,maxWidth=Math.min(280,right-left-12),lines=[];let line='';
     for(const word of g.name.split(' ')){if(line&&(line+' '+word).length*8>maxWidth-24){lines.push(line);line=word}else line+=(line?' ':'')+word}if(line)lines.push(line);
     const w=Math.min(maxWidth,Math.max(...lines.map(s=>s.length))*8+24),h=lines.length*22+16,px=Math.max(left+6,Math.min(right-w-6,position[0]-w/2)),py=position[1]-h-22>=top?position[1]-h-22:position[1]+22;
     const popup=svg.append('g').attr('class','island-name-popup').attr('pointer-events','none');
     popup.append('path').attr('d',`M${position[0]},${position[1]}L${Math.max(px+12,Math.min(px+w-12,position[0]))},${py>position[1]?py:py+h}`).attr('stroke',g.color).attr('stroke-width',2);
     popup.append('rect').attr('x',px).attr('y',py).attr('width',w).attr('height',h).attr('rx',10).attr('fill','white').attr('stroke',g.color).attr('stroke-width',2);
     const text=popup.append('text').attr('fill','#172344').attr('font-size',16).attr('font-weight',650);lines.forEach((s,i)=>text.append('tspan').attr('x',px+12).attr('y',py+25+i*22).text(s));
    }
   }
   el('island-controls').hidden=projection!=='islands';el('bm-space').disabled=projection==='islands';el('bm-clear-island').hidden=activeIsland===null;const visibleGroups=new Set(visible.map(b=>islandGroup(b)?.id).filter(v=>v!=null));el('bm-scope-note').textContent=tourMode?'250 discovery books'+(el('bm-owned').checked?' + 74 of L’s books':'')+' · '+visibleGroups.size+' DBSCAN islands':'Your rated books and wishlist';renderIslandGuide();const vm=payload.view_metrics[space];
   el('bm-projection-note').textContent=tourMode?blendReferences?(el('bm-owned').checked?'L’s books are in front. ':'')+'Discovery books form the background. '+(heatEnabled?'Warm areas hold higher book ratings; cool areas hold lower ratings. ':'')+'Unblend to inspect them. Numbers match the legend below.':'Discovery books are individually clickable. Stars mark L’s rated books; hollow diamonds mark her wishlist. Numbers match the legend below.':projection==='pca'?'★ Your target · '+(100*vm.pca_variance_explained.reduce((a,b)=>a+b,0)).toFixed(1)+'% of book variance shown':projection==='islands'?'UMAP islands · Nomic descriptions · '+el('bm-reference').selectedOptions[0].textContent+'. Tightness changes the display; recommendations use the original vectors.':'Explore nearby stories in t-SNE.';
   if(projection==='islands')svg.selectAll('.bm-axis,.axis-title').remove();
   svg.selectAll('.tick text').each(function(){const box=this.getBBox();if(box.width>55&&width<450)this.textContent=Number(this.textContent).toFixed(1)});
 }
 function renderIslandGuide(){
  const guide=el('island-guide');guide.replaceChildren();if(projection!=='islands'||!el('bm-island-names').checked)return;
  const title=document.createElement('h3');title.textContent='What makes each island?';guide.append(title);
  const grid=document.createElement('div');grid.className='island-grid';guide.append(grid);
  for(const g of mapGroups()){
   const members=books.filter(b=>g.member_ids.includes(b.id)&&isVisible(b));if(members.length<(tourMode?1:3))continue;
   const card=document.createElement('details');card.className='island-card'+(activeIsland===g.id?' is-active':'');card.style.setProperty('--island-color',g.color||'#596cc6');
   const heading=document.createElement('h4');heading.textContent=g.name;const badge=document.createElement('span');badge.className='island-number';badge.textContent=mapGroups().findIndex(v=>v.id===g.id)+1;heading.prepend(badge);const count=document.createElement('small');count.className='island-count';count.textContent=members.length+' '+(g.kind==='Book'?'books':'screen stories')+' on this map';
   const description=document.createElement('p');description.className='island-description';description.textContent=g.description||g.tagline;const overview=document.createElement('summary');overview.className='island-overview';overview.append(heading);card.append(overview);const body=document.createElement('div');body.className='island-card-body';body.append(count,description);
   const shared=document.createElement('b');shared.className='island-word-heading';shared.textContent='Words that bring them together';const chips=document.createElement('div');chips.className='island-word-group';for(const phrase of g.word_group||g.keywords?.slice(0,3)||[]){const chip=document.createElement('span');chip.textContent=phrase;chips.append(chip)}overview.append(shared,chips);
   if(g.name_embedding){const fit=g.name_embedding,details=document.createElement('details');details.className='island-name-fit';const label=document.createElement('summary');label.textContent='How this name fits';details.append(label);const note=document.createElement('p');note.textContent='We embedded “'+g.name+'” itself. '+(fit.own_centroid_rank===1?'Its closest island center is this one.':'This name ranks this island #'+fit.own_centroid_rank+'.')+' Cosine similarity: '+fit.cosine.toFixed(3)+' (previous name: '+fit.previous_cosine.toFixed(3)+').';details.append(note);const nearby=document.createElement('p');nearby.textContent='Books nearest to the name: '+fit.nearest_book_ids.slice(0,4).map(id=>books[id].title).join(' · ');details.append(nearby);const rounds=document.createElement('p');rounds.className='muted';rounds.textContent=fit.rounds.length+' search rounds · '+fit.rounds[fit.rounds.length-1].candidate_count+' names tested';details.append(rounds);body.append(details)}
   const action=document.createElement('button');action.className='island-highlight';action.textContent=activeIsland===g.id?'Show all islands':'Highlight this island';action.setAttribute('aria-pressed',String(activeIsland===g.id));action.onclick=()=>{activeIsland=activeIsland===g.id?null:g.id;draw()};body.append(action);
   if(g.word_evidence?.length){const details=document.createElement('details');details.className='island-evidence';const summary=document.createElement('summary');summary.textContent='More words behind this island';details.append(summary);const basis=document.createElement('p');basis.textContent='Across all '+g.member_ids.length+' stories in this island:';details.append(basis);const list=document.createElement('ul');for(const word of g.word_evidence){const li=document.createElement('li');const term=document.createElement('b');term.textContent=word.phrase;li.append(term,document.createTextNode(' · '+word.book_count+' of '+word.member_count+' descriptions'));list.append(li)}details.append(list);body.append(details)}
   const examples=document.createElement('div');examples.className='island-examples';const caption=document.createElement('b');caption.textContent='A few books here';if(g.kind!=='Book')caption.textContent='A few stories here';examples.append(caption);
   const ordered=[...(tourMode&&blendReferences?members.filter(isOwned).map(b=>b.id):[]),...g.representative_ids.filter(id=>members.some(b=>b.id===id)),...members.map(b=>b.id)];for(const id of [...new Set(ordered)].slice(0,4)){const button=document.createElement('button');button.textContent=books[id].title;button.disabled=tourMode&&blendReferences&&!isOwned(books[id]);if(button.disabled)button.title='Unblend discovery books to open this title';button.onclick=()=>{activeIsland=g.id;inspect(id);el('bm-detail').scrollIntoView({behavior:'smooth',block:'nearest'})};examples.append(button)}body.append(examples);card.append(body);grid.append(card)
  }
 }
 for(const id of ['bm-reference','bm-tight','bm-island-names'])el(id).addEventListener('change',()=>{activeIsland=null;draw()});
 el('bm-owned').addEventListener('change',()=>{syncBlendControl();if(tourMode&&!inTour(books[selected])&&!(blendReferences&&isOwned(books[selected])))selected=books.find(isTourBook).id;inspect(selected)});el('bm-pool').addEventListener('change',rank);
 if(payload.expansion){const e=payload.expansion;el('expansion-results').textContent='We added 50 genre books, then 200 more. These books add descriptions, not personal ratings. '+(e.error_summary||'The rating model stays unchanged.');const table=document.createElement('table');table.innerHTML='<thead><tr><th>MAP COLLECTION</th><th>ORIGINAL 74 · TRUST</th><th>NEAREST FIVE RETAINED</th></tr></thead>';const body=document.createElement('tbody');for(const r of e.layout_trials.filter(r=>r.layout==='tight')){const tr=document.createElement('tr');const a=document.createElement('td'),b=document.createElement('td');a.textContent=({original:'Original collection',plus50:'+50 genre books',plus250:'+250 genre books'})[r.pool];b.textContent=r.original74_trustworthiness.toFixed(3);const c=document.createElement('td');c.textContent=Math.round(r.original74_neighbor_recall*100)+'%';tr.append(a,b,c);body.append(tr)}table.append(body);el('layout-results').append(table)}
 const modelLabels={mean:'Mean-rating baseline',semantic_knn:'Semantic: book neighbors',semantic_pooled:'Semantic: books + screen pooled',semantic_balanced:'Semantic: balanced books + screen',metric_books:'Pull + push: books',metric_with_movies:'Pull + push: books + screen',repulsion_books:'Repulsion only: books',repulsion_with_movies:'Repulsion only: books + screen'};
 Object.entries(modelLabels).forEach(([name,label])=>{const row=document.createElement('tr'),td=document.createElement('td'),value=document.createElement('td');td.textContent=label;value.textContent=payload.validation.scores[name].mae.toFixed(3);value.className='tabular-nums';row.append(td,value);el('bm-validation-table').append(row)});
 el('bm-validation').textContent=payload.validation.outer_folds+' books tested one at a time. Lower error is better. The balanced model blends 75% book neighbors and 25% screen neighbors.';
 el('bm-projection').addEventListener('change',e=>{projection=e.target.value;if(projection==='islands'){space='encoder_nomic_original';el('bm-space').value=space;rank()}el('bm-area-rating').textContent='';draw()});el('bm-book').addEventListener('change',e=>inspect(Number(e.target.value)));el('bm-shift').addEventListener('input',e=>{shift=Number(e.target.value);rank()});el('bm-quality').addEventListener('change',rank);
 el('bm-space').addEventListener('change',e=>{space=e.target.value;el('bm-area-rating').textContent='';rank();inspect(selected)});el('bm-movies').addEventListener('change',draw);el('bm-heat-source').addEventListener('change',()=>{el('bm-area-rating').textContent='';draw()});
 el('bm-score-mode').addEventListener('change',rank);
 el('bm-outliers').addEventListener('change',()=>{el('bm-area-rating').textContent='';draw()});
 el('bm-heat').addEventListener('change',()=>{el('bm-heat-legend').hidden=!el('bm-heat').checked;el('bm-area-rating').textContent='';draw()});el('bm-bandwidth').addEventListener('input',()=>{el('bm-bandwidth-value').textContent=el('bm-bandwidth').value+'%';el('bm-area-rating').textContent='';draw()});

 const catalog=document.getElementById('catalog');
 function renderCatalog(){
  const search=document.getElementById('library-search').value.toLowerCase(), filter=document.getElementById('library-filter').value;
  const found=books.filter(b=>(filter==='all'||filter==='screen'&&b.kind==='Film / TV'||filter==='books'&&b.kind==='Book'||b.status===filter||b.cohort===filter)&&[b.title,b.author,b.genre].join(' ').toLowerCase().includes(search));
  catalog.replaceChildren(); document.getElementById('library-count').textContent=found.length+' stories';
  found.forEach(b=>{const tr=document.createElement('tr');const td=document.createElement('td'),button=document.createElement('button');button.className='catalog-title';button.textContent=b.title;button.onclick=()=>{inspect(b.id);document.getElementById('atlas').scrollIntoView({behavior:'smooth'})};td.append(button);const maker=document.createElement('small');maker.textContent=b.author;td.append(maker);tr.append(td);for(const val of [b.kind,b.status,b.rating==null?'—':b.rating.toFixed(2).replace(/0$/,'')+' ★',b.genre]){const cell=document.createElement('td');cell.textContent=val;tr.append(cell)}catalog.append(tr)});
 }
 document.getElementById('library-search').addEventListener('input',renderCatalog);document.getElementById('library-filter').addEventListener('change',renderCatalog);renderCatalog();
 document.querySelectorAll('[data-inspect]').forEach(button=>button.onclick=()=>{inspect(Number(button.dataset.inspect));document.getElementById('atlas').scrollIntoView({behavior:'smooth'})});

 if(payload.research_progress){const r=payload.research_progress;document.getElementById('research-progress').textContent='Current nested error: '+r.nested_head_mae.toFixed(3)+' stars. Target: 0.250 stars. We tested '+r.configuration_count+' settings across six model families.';for(const f of r.families){const tr=document.createElement('tr'),name=document.createElement('td'),score=document.createElement('td');name.textContent=({knn:'Tuned nearest neighbors',ridge:'Kernel ridge',svr:'Support-vector regression',transfer:'Screen transfer',author_blend:'Author + neighbor blend',constant:'Constant baseline'})[f.name];score.textContent=f.mae.toFixed(3);tr.append(name,score);document.getElementById('research-heads').append(tr)}}
 if(payload.encoder_comparison){const tbody=document.getElementById('encoder-results');for(const row of payload.encoder_comparison){const tr=document.createElement('tr');for(const key of ['label','dimensions','book_only','pooled','balanced','screen_mae']){const td=document.createElement('td');td.textContent=typeof row[key]==='number'&&key!=='dimensions'?row[key].toFixed(3):row[key];tr.append(td)}tbody.append(tr)}document.getElementById('encoder-selection').textContent='Default map: Nomic original descriptions. Default rating model: tuned median book neighbors.';document.getElementById('research-count').textContent=payload.research_coverage.praises+' praise notes · '+payload.research_coverage.criticisms+' criticism notes';}
 new ResizeObserver(draw).observe(el('bm-chart'));setTourMode(true);
})();
