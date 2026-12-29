(() => {
  const root = document.querySelector('#comparison');
  const stage = root.querySelector('.stage');
  const models = root.querySelector('.models');
  const tasks = root.querySelectorAll('[data-task]');
  // Model order follows the columns in each comparison row in figs.pptx.
  const edits = ['BAGEL', 'SpatialEdit-16B', 'Qwen-Image-Edit', 'SenseNova-U1', 'GPT-Image-2.5'];
  const patterns = ['InstanceDiffusion', 'EliGen', 'MIGC', 'ConsistCompose', 'MetaPoint', 'SenseNova-U1'];
  const grounded = patterns.slice(1);
  const scenes = ['Janus-Pro-7B', 'OmniGen2', 'Qwen-Image', 'BAGEL', 'Hunyuan-Image', 'SenseNova-U1'];
  const rows = {
    editing: [
      ['postcard', edits], ['spices', edits], ['plush', ['OmniGen2', ...edits.slice(0, 4)]]
    ],
    generation: [
      ['breakfast', grounded], ['grill', grounded],
      ['bicycles', ['EliGen', 'InstanceDiffusion', 'MIGC', 'ConsistCompose', 'MetaPoint']],
      ['mirrors', scenes], ['flags', scenes], ['diners', scenes],
      ['cookies', grounded], ['weekend', grounded],
      ['doughnuts', patterns], ['stones', patterns], ['macaron-type', patterns]
    ]
  };
  function modelUrl(name, index) {
    const key = name + '-' + index;
    return 'assets/comparison/' + key + (key === 'flags-0' ? '.jpeg' : '.png');
  }
  for (const [name, methods] of Object.values(rows).flat()) {
    methods.forEach((_, i) => planViews.enqueue(modelUrl(name, i)));
  }
  for (const name of ['postcard-with', 'postcard-without', 'wallet-without']) {
    planViews.enqueue('assets/comparison/' + name + '.png');
  }
  let task = 'editing';
  let index = 0;
  let selected = 'SenseNova-U1';

  planViews.bindPlanSwitch(root.querySelector('.plan'), stage);

  function panel(item, label, url) {
    const card = document.createElement('figure');
    const link = document.createElement('a');
    link.href = url;
    link.target = '_blank';
    link.rel = 'noopener';
    link.title = 'Open original image';
    const image = new Image();
    image.alt = label;
    image.loading = 'lazy';
    planViews.loadPreview(image, url);
    const overlay = document.createElement('span');
    overlay.className = 'overlay';
    if (item.source) planViews.annotate(overlay, item.operations, label === 'Input');
    else planViews.drawBoxes(overlay, item.plan);
    // Align the overlay with the contained image, excluding letterboxing.
    image.onload = () => {
      const scale = (image.naturalWidth / image.naturalHeight) / (item.result[1] / item.result[2]);
      overlay.style.width = Math.min(1, scale) * 100 + '%';
      overlay.style.height = Math.min(1, 1 / scale) * 100 + '%';
    };
    const viewport = document.createElement('span');
    viewport.className = 'detail-view';
    viewport.append(image, overlay);
    link.append(viewport);
    const caption = document.createElement('figcaption');
    caption.textContent = label;
    card.append(link, caption);
    return card;
  }

  function render() {
    const [name, methods] = rows[task][index];
    const item = preciseExamples[task].find(example => example.name === name);
    root.querySelectorAll('[data-note]').forEach(note => {
      note.hidden = note.dataset.note !== task;
    });
    tasks.forEach(btn => btn.setAttribute('aria-pressed', btn.dataset.task === task));
    root.querySelector('.case-bar p').textContent =
      (index + 1) + ' / ' + rows[task].length + ' · ' + (item.instruction || item.caption);
    stage.style.setProperty('--ratio', item.result[1] + ' / ' + item.result[2]);
    const slot = document.createElement('div');
    slot.setAttribute('aria-live', 'polite');
    const result = 'assets/examples/' + item.result[0];
    stage.replaceChildren(slot, panel(item, 'PreciseGen', result));
    stage.prepend(item.source ? panel(item, 'Input', 'assets/examples/' + item.source[0]) : planViews.layoutFigure(item));
    function choose(method) {
      selected = method;
      for (const button of models.children) button.setAttribute('aria-pressed', button.textContent === method);
      slot.replaceChildren(panel(item, method, modelUrl(name, methods.indexOf(method))));
    }
    models.replaceChildren(...methods.map(method => {
      const button = document.createElement('button');
      button.textContent = method;
      planViews.warm(button, () => [modelUrl(name, methods.indexOf(method))]);
      button.onclick = () => choose(method);
      return button;
    }));
    choose(methods.includes(selected) ? selected : methods[methods.length - 1]);
  }
  tasks.forEach(btn => btn.onclick = () => {
    task = btn.dataset.task;
    index = 0;
    render();
  });
  function step(delta) {
    const count = rows[task].length;
    index = (index + delta + count) % count;
    render();
  }
  root.querySelector('.prev').onclick = () => step(-1);
  root.querySelector('.next').onclick = () => step(1);
  render();

  const study = document.querySelector('#ablation');
  const grid = study.querySelector('.stage');
  const zoom = study.querySelector('.zoom');
  // PreciseGen-Demo slides 11–12 and 14–15, per column.
  // [left%, top%, width%, height%, boundary segments%]
  const zones = {
    postcard: [
      [[67.749, 29.558, 15.538, 11.418, [[42.667, 50.809, 42.667, 100.0], [42.667, 50.809, 100.0, 50.809]]], [83.287, 51.289, 15.539, 11.418, [[83.111, 0.0, 83.111, 58.872], [0.0, 58.872, 83.111, 58.872]]]],
      [[67.708, 28.768, 15.625, 13.052, [[40.447, 47.184, 40.447, 100.0], [40.447, 47.184, 100.003, 47.184]]], [83.264, 50.46, 15.625, 13.051, [[84.89, 0.0, 84.89, 61.271], [0.0, 61.266, 84.89, 61.266]]]],
      [[67.749, 28.729, 15.538, 13.076, [[40.444, 47.184, 40.444, 100.0], [40.444, 47.184, 100.0, 47.184]]], [83.287, 50.46, 15.539, 13.076, [[85.332, 0.0, 85.332, 61.271], [0.0, 61.266, 85.335, 61.266]]]]
    ],
    wallet: [
      [[77.018, 25.098, 14.649, 12.304, [[0.0, 42.062, 100.0, 42.062]]], [68.685, 43.262, 14.648, 12.304, [[32.001, 0.0, 32.001, 100.0]]]],
      [[77.018, 24.316, 14.649, 13.868, [[0.0, 40.143, 100.0, 40.143]]], [68.685, 42.48, 14.648, 13.868, [[30.223, 0.0, 30.223, 100.0]]]],
      [[77.018, 24.316, 14.649, 13.868, [[0.0, 40.143, 100.0, 40.143]]], [68.685, 42.48, 14.648, 13.868, [[30.223, 0.0, 30.223, 100.0]]]]
    ],
  };
  function detailPanel(item, label, url, column) {
    const card = panel(item, label, url);
    const overview = card.querySelector('a');
    const frame = overview.querySelector('.overlay');
    const names = item.name === 'postcard' ? ['upper left corner', 'lower right corner'] : ['top edge', 'left edge'];
    // Preserve the slide centers at the same pixel scale across all six originals.
    const [width,height] = item.name === 'wallet' ? [1536,1024] : column === 1 ? [1440,1088] : [1448,1086];
    const w = 22500 / width, h = 14200 / height;
    zones[item.name][column].forEach(([left,top,oldW,oldH,lines], i) => {
      const x = left + (oldW-w)/2, y = top + (oldH-h)/2;
      // Extend guides to the new crop edges while preserving their source coordinates.
      const project = (v,scale) => v <= 0 ? 0 : v >= 100 ? 100 : 50 + (v-50)*scale;
      const px = v => project(v,oldW/w);
      const py = v => project(v,oldH/h);
      const marker = document.createElement('span');
      marker.className = 'zone zone-' + i;
      marker.style.cssText = `left:${x}%;top:${y}%;width:${w}%;height:${h}%`;
      const letter = i ? 'B' : 'A';
      marker.dataset.letter = letter;
      frame.append(marker);
      const heading = document.createElement('div');
      heading.className = 'crop-heading zone-' + i;
      const badge = document.createElement('span');
      badge.textContent = letter;
      const magnifier = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      magnifier.setAttribute('viewBox','0 0 24 24');
      magnifier.setAttribute('aria-hidden','true');
      magnifier.innerHTML = '<circle cx="10" cy="10" r="7"/><path d="M15 15L22 22M7 10H13M10 7V13"/>';
      heading.append(badge, magnifier, 'Zoom');
      const detail = overview.cloneNode(false);
      detail.className = 'crop zone-' + i;
      detail.style.aspectRatio = '225 / 142';
      const image = new Image();
      image.alt = label + ' · ' + names[i];
      image.loading = 'lazy';
      image.style.cssText = `width:${10000/w}%;height:${10000/h}%;left:${-100*x/w}%;top:${-100*y/h}%`;
      planViews.loadPreview(image, url);
      const guides = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      guides.setAttribute('viewBox','0 0 100 100');
      guides.setAttribute('preserveAspectRatio','none');
      guides.innerHTML = lines.map(([a,b,c,d]) => `<path d="M${px(a)} ${py(b)}L${px(c)} ${py(d)}"/>`).join('');
      detail.append(image, guides);
      card.append(heading, detail);
    });
    return card;
  }
  const samples = ['postcard', 'wallet'];
  let current = 0;
  planViews.bindPlanSwitch(study.querySelector('.plan'), grid);
  function showStudy(delta) {
    current = (current + delta + samples.length) % samples.length;
    const name = samples[current];
    const item = preciseExamples.editing.find(example => example.name === name);
    const result = name === 'postcard' ? 'assets/comparison/postcard-with.png' : 'assets/examples/' + item.result[0];
    study.querySelector('.case-bar p').textContent = (current + 1) + ' / ' + samples.length + ' · ' + item.instruction;
    grid.style.setProperty('--ratio', item.result[1] + ' / ' + item.result[2]);
    grid.replaceChildren(
      detailPanel(item, 'Input', 'assets/examples/' + item.source[0], 0),
      detailPanel(item, 'w/o Boundary-Aligned RoPE', 'assets/comparison/' + name + '-without.png', 1),
      detailPanel(item, 'w/ Boundary-Aligned RoPE', result, 2)
    );
  }
  zoom.onclick = () => {
    const hidden = grid.classList.toggle('hide-details');
    zoom.setAttribute('aria-expanded', String(!hidden));
    zoom.textContent = hidden ? 'Show details' : 'Hide details';
  };
  study.querySelector('.prev').onclick = () => showStudy(-1);
  study.querySelector('.next').onclick = () => showStudy(1);
  showStudy(0);
})();
