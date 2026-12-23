(() => {
  const figure = document.querySelector('.routing');
  const map = figure.querySelector('.route-map');
  const hint = figure.querySelector('figcaption');
  const messages = {
    all: hint.textContent,
    source: 'Source [60, 200, 580, 750] · Only tokens inside the original box can attend to “An orange-and-white cat wearing a blue teal bandana.”',
    target: 'Target [500, 200, 1020, 750] · Only tokens inside the centered box can attend to “An orange-and-white cat wearing a yellow bandana.”'
  };
  // Coordinates measured on a 1200-wide preview of planning.png.
  // Cat, caption and box, token box, token rows, mask column, unmasked cells.
  const regions = {
    source: [[14,79,57,62],[246,97,319,62],[655,113,41,43],[799,115,21,41],[842,72,21,186],[842,115,21,41]],
    target: [[1072,79,57,62],[246,161,319,62],[687,193,41,42],[799,196,21,42],[862,72,21,186],[862,196,21,42]]
  };
  let selected = 'all';
  function show(key) {
    if (figure.dataset.view === key) return;
    figure.dataset.view = key;
    hint.textContent = messages[key];
    map.querySelector('svg')?.remove();
    if (key === 'all') return;
    const rects = regions[key].map(([x,y,w,h],i) =>
      `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="2" stroke-width="${i===4?1:3}"/>`).join('');
    map.insertAdjacentHTML('afterbegin', `<svg aria-hidden="true" viewBox="0 0 1200 292" preserveAspectRatio="none">
      <defs><mask id="route-cut"><rect width="100%" height="100%" fill="white"/><g fill="black">${rects}</g></mask></defs>
      <rect width="100%" height="100%" fill="white" opacity=".67" mask="url(#route-cut)"/>
      <g stroke="var(--ink)" fill="var(--ink)" fill-opacity=".06">${rects}</g></svg>`);
  }
  for (const [key, boxes] of Object.entries(regions)) {
    boxes.slice(0,5).forEach(([x,y,w,h],i) => {
      const button = document.createElement('button');
      button.dataset.route = key;
      button.tabIndex = -1; // Equivalent keyboard controls above the diagram.
      button.setAttribute('aria-label', 'Trace ' + key + ' caption');
      if (!i) button.className = 'cat';
      button.style.cssText = `left:${x/12}%;top:${y/2.92}%;width:${w/12}%;height:${h/2.92}%`;
      map.append(button);
    });
  }
  function select(key) {
    selected = key;
    figure.querySelectorAll('[aria-pressed]').forEach(b => b.setAttribute('aria-pressed', b.dataset.route === key));
    show(key);
  }
  figure.querySelectorAll('button').forEach(button => {
    const key = button.dataset.route;
    button.onpointerenter = e => { if (e.pointerType === 'mouse') show(key); };
    button.onpointerleave = () => show(selected);
    button.onclick = () => select(selected === key ? 'all' : key);
  });
  figure.onkeydown = e => { if (e.key === 'Escape') select('all'); };
})();
