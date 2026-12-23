(() => {
  const art = document.querySelector('.rope-art');
  const photo = art.querySelector('img');
  // Reuse the paper's pixels. Cover the printed edge with an adjacent strip
  // and magnify the same token in the original pink frame.
  function start() {
    art.insertAdjacentHTML('beforeend', `<svg viewBox="0 0 1410 865">
      <defs>
        <image id="paper-photo" href="${photo.src}" width="1410" height="865"/>
        <g id="clean-token">
          <use href="#paper-photo"/>
          <svg x="386" y="261" width="11" height="6" viewBox="386 255 11 6"><use href="#paper-photo"/></svg>
          <svg x="397" y="261" width="6" height="342" viewBox="403 261 6 342"><use href="#paper-photo"/></svg>
        </g>
        <marker id="tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path fill="white" d="M0 0L10 5 0 10 3 5Z"/></marker>
      </defs>
      <svg x="397" y="261" width="6" height="342" viewBox="403 261 6 342"><use href="#paper-photo"/></svg>
      <path id="box-edge" fill="none" stroke="#8bdd71" stroke-width="4" stroke-dasharray="12 5"/>
      <svg x="997" y="160" width="365" height="359" viewBox="386 246 81 75" preserveAspectRatio="none">
        <use href="#clean-token"/>
      </svg>
      <path id="corner" fill="none" stroke="#91e677" stroke-width="6" stroke-dasharray="27 13"/>
      <path id="shift" stroke="white" stroke-width="5" marker-end="url(#tip)"/>
      <g stroke="white" stroke-width="4">
        <circle cx="1180" cy="340" r="15"/>
        <circle id="aligned" cy="246" r="16" fill="#792165"/>
      </g>
      <g font-family="Georgia,serif" font-size="58" font-style="italic">
        <text x="1190" y="404">p<tspan dy="12" font-size="38">u</tspan></text>
        <text id="pt" y="212" fill="#792165">p̃<tspan dy="12" font-size="38">u</tspan></text>
      </g>
      <rect class="drag" x="995" y="158" width="369" height="363" fill="transparent" tabindex="0" role="slider" aria-label="Box edge within the enlarged token" aria-valuemin="0" aria-valuemax="100"/>
    </svg>`);
    const find = s => art.querySelector(s);
    const drag = find('.drag');
    let value=0, frame, origin;
    function draw(t) {
      value=Math.min(1,Math.max(0,t));
      const edge=400+55*value;
      const x=997+(edge-386)*365/81;
      find('#box-edge').setAttribute('d',`M397 264H${edge}V599H397`);
      find('#corner').setAttribute('d',`M997 246H${x}V519`);
      const scale=22/Math.hypot(x-1180,94);
      find('#shift').setAttribute('d',`M1180 340L${x+(1180-x)*scale} ${246+94*scale}`);
      find('#aligned').setAttribute('cx',x);
      find('#pt').setAttribute('x',x-33);
      drag.setAttribute('aria-valuenow',Math.round(value*100));
    }
    function tick(now) {
      origin ??= now;
      const t=Math.min(1,(now-origin)/4800);
      draw((1-Math.cos(2*Math.PI*t))/2);
      if(t<1) frame=requestAnimationFrame(tick);
    }
    const observer=new IntersectionObserver(([entry])=>{
      if(entry.isIntersecting) {
        observer.disconnect();
        frame=requestAnimationFrame(tick);
      }
    },{threshold:.55});
    draw(0);
    if(!matchMedia('(prefers-reduced-motion: reduce)').matches) observer.observe(art);
    function stop(){observer.disconnect();cancelAnimationFrame(frame);}
    function move(e) {
      const r=art.getBoundingClientRect();
      draw((((e.clientX-r.left)*1410/r.width-997)*81/365-14)/55);
    }
    drag.onpointerdown=e=>{
      if(!e.isPrimary || e.button!==0) return;
      stop();
      drag.setPointerCapture(e.pointerId);
      move(e);
    };
    drag.onpointermove=e=>{if(drag.hasPointerCapture(e.pointerId)) move(e)};
    drag.onkeydown=e=>{
      const next={ArrowLeft:value-.05,ArrowRight:value+.05,Home:0,End:1}[e.key];
      if(typeof next==='number'){e.preventDefault();stop();draw(next);}
    };
  }
  if(photo.naturalWidth) start();
  else photo.addEventListener('load',start,{once:true});
})();
