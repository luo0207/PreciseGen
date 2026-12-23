(() => {
  const root = document.querySelector('#explore');
  const get = id => root.querySelector('#ex-' + id);
  const slider = get('slider');
  const configs = {
    source: {left: 0.35, edge: 319, crop: '8 60 158 105', color: '#008352'},
    target: {left: 2.25, edge: 577, crop: '1029 60 158 105', color: '#235ed7'}
  };
  let mode, cell;
  const columns = Array.from({length:8}, (_,i) => i);
  get('grid').innerHTML = columns.map(i => `<path d="M${40*i} 0v200" stroke="#ffffff99"/>
    <text x="${40*i+20}" y="106" text-anchor="middle" fill="white" stroke="#192439" stroke-width="3" paint-order="stroke" font-weight="bold">${i+1}</text>`).join('') +
    [1,2,3,4].map(i => `<path d="M0 ${40*i}h320" stroke="white" opacity="${i===2||i===3?1:.5}"/>`).join('');
  get('views').innerHTML = ['Standard RoPE','Boundary-Aligned RoPE'].map((name,i) =>
    `<div class="ex-card"><strong>${name}</strong><output></output>
      <div class="ex-drag ex-zoom"><div class="ex-fill"></div><i class="ex-edge"></i>
      <span class="ex-dot"></span>${i?'<span class="ex-shift"></span><span class="ex-dot aligned"></span>':''}</div>
      <div class="ex-bar"><span></span><span></span></div></div>`).join('');
  const rows = ['Token','Instruction','Source','Target'];
  get('table').innerHTML = rows.map((name,r) => '<span>'+name+'</span>'+columns.map(i =>
    `<b>${r?'':i+1}</b>`).join('')).join('');
  const cells = get('table').querySelectorAll('b');
  function render() {
    const left = configs[mode].left;
    const x = slider.valueAsNumber / 100;
    cell = Math.ceil(x)-1;
    const offset = x-cell;
    root.style.setProperty('--edge', x*12.5+'%');
    root.style.setProperty('--local', offset*100+'%');
    get('box').setAttribute('width', (x-left)*40);
    get('x').textContent = 'x = '+x.toFixed(2);
    cells.forEach((el,n) => {
      const i=n%8, r=Math.floor(n/8);
      const open = r===1 || (r===(mode==='source'?2:3) && i+1>left && i<x);
      el.className = r ? open ? r===1?'global':'visible' : 'blocked' : i===cell?'current':'';
      if(r) el.textContent = open?'✓':'–';
    });
    get('count').textContent = (cell+1-Math.floor(left))+' of 8 tokens overlap the box in this row.';
    root.querySelectorAll('.ex-card').forEach((card,i) => {
      card.querySelector('output').textContent = 'x = '+(i?x:cell+.5).toFixed(2);
      const ticks = card.querySelectorAll('.ex-bar span');
      ticks[0].textContent=cell;
      ticks[1].textContent=cell+1;
    });
    get('delta').textContent = 'Token '+(cell+1)+' · Δx = '+(offset>.5?'+':'')+((slider.valueAsNumber-cell*100-50)/100).toFixed(2);
  }
  function reset(key) {
    mode=key;
    const config=configs[key];
    root.style.setProperty('--tone',config.color);
    root.querySelectorAll('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.mode===key));
    get('crop').setAttribute('viewBox',config.crop);
    get('box').setAttribute('x',config.left*40);
    slider.min=(Math.floor(config.left)+1)*100+1;
    slider.value=config.edge;
    render();
  }
  root.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>reset(b.dataset.mode));
  get('reset').onclick=()=>reset(mode);
  slider.oninput=render;
  root.querySelectorAll('.ex-drag').forEach(area=>{
    let startCell;
    function move(e) {
      const rect=area.getBoundingClientRect();
      const t=Math.min(1, Math.max(0,(e.clientX-rect.left)/rect.width));
      slider.value=area===get('image')?Math.round(t*800):startCell*100+Math.max(1,Math.round(t*100));
      render();
    }
    area.onpointerdown=e=>{
      if(!e.isPrimary || e.button!==0) return;
      startCell=cell;
      area.setPointerCapture(e.pointerId);
      move(e);
    };
    area.onpointermove=e=>{if(area.hasPointerCapture(e.pointerId)) move(e);};
  });
  document.querySelector('.routing').addEventListener('click',e=>{
    const key=e.target.dataset.route;
    if(configs[key] && mode!==key) reset(key);
  });
  reset('source');
  root.hidden=false;
})();
