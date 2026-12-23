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
  function detailPanel(item, label, url) {
    const card = panel(item, label, url);
    const overview = card.querySelector('a');
    overview.className = 'overview';
    const detail = overview.cloneNode(false);
    detail.className = 'crop';
    const image = new Image();
    image.alt = label + ' · 2.5× detail';
    image.loading = 'lazy';
    planViews.loadPreview(image, url);
    detail.append(image);
    card.append(detail);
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
    // A 2.5× crop covers 40% of each axis. Keep the same region across columns.
    grid.style.setProperty('--crop-y', name === 'postcard' ? '27.6%' : '30%');
    grid.replaceChildren(
      detailPanel(item, 'Input', 'assets/examples/' + item.source[0]),
      detailPanel(item, 'w/o Boundary-Aligned RoPE', 'assets/comparison/' + name + '-without.png'),
      detailPanel(item, 'w/ Boundary-Aligned RoPE', result)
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
