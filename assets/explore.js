(() => {
  const art = document.querySelector('.rope-art');
  const photo = art.querySelector('img');
  function start() {
    // Magnify the printed boundary token without changing its bounding box.
    art.insertAdjacentHTML('beforeend', `<svg viewBox="0 0 1410 865">
      <svg x="997" y="160" width="365" height="359" viewBox="386 246 81 75" preserveAspectRatio="none">
        <image href="${photo.src}" width="1410" height="865"/>
      </svg>
      <g id="trajectory" stroke="white" stroke-width="5">
        <path d="M1180 340L1078 260"/>
        <path d="M1075 257l16 4-9 11Z" fill="white" stroke="none"/>
      </g>
      <circle cx="1180" cy="340" r="15" stroke="white" stroke-width="4"/>
      <circle id="aligned" cx="1060" cy="246" r="16" fill="#792165" stroke="white" stroke-width="4"/>
      <g font-family="Georgia,serif" font-size="58" font-style="italic">
        <text x="1190" y="404">p<tspan dy="12" font-size="38">u</tspan></text>
        <text id="pt" x="1027" y="212" fill="#792165">p̃<tspan dy="12" font-size="38">u</tspan></text>
      </g>
      <rect class="replay" x="995" y="158" width="369" height="363" fill="transparent" tabindex="0" role="button" aria-label="Replay position alignment"/>
    </svg>`);
    const find = s => art.querySelector(s);
    const dot = find('#aligned'), arrow = find('#trajectory'), label = find('#pt');
    const reduced = matchMedia('(prefers-reduced-motion: reduce)');
    let frame, restart;
    function stop() {
      cancelAnimationFrame(frame);
      clearTimeout(restart);
    }
    function draw(t) {
      dot.setAttribute('cx',1180-120*t);
      dot.setAttribute('cy',340-94*t);
      dot.style.opacity=Math.min(1,t*12);
      arrow.setAttribute('transform',`translate(1180 340) scale(${t}) translate(-1180 -340)`);
      label.style.opacity=Math.max(0,(t-.85)/.15);
    }
    function play() {
      stop();
      const startTime=performance.now();
      function tick(now) {
        const t=Math.min(1,Math.max(0,(now-startTime-450)/1450));
        draw(t*t*(3-2*t));
        if(t<1) frame=requestAnimationFrame(tick);
        else if(!reduced.matches) restart=setTimeout(play,2000);
      }
      draw(0);
      frame=requestAnimationFrame(tick);
    }
    let visible=false;
    function sync() {
      stop();
      if(reduced.matches) draw(1);
      else if(visible && !document.hidden) play();
    }
    const observer=new IntersectionObserver(([entry])=>{
      visible=entry.intersectionRatio>=.55;
      sync();
    },{threshold:.55});
    if(!reduced.matches) draw(0);
    observer.observe(art);
    reduced.addEventListener('change',sync);
    document.addEventListener('visibilitychange',sync);
    find('.replay').onclick=play;
    find('.replay').onkeydown=e=>{
      if(e.key==='Enter'||e.key===' '){e.preventDefault();play();}
    };
  }
  if(photo.naturalWidth) start();
  else photo.addEventListener('load',start,{once:true});
})();
