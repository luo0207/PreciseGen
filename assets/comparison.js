(() => {
  const root = document.querySelector('#comparison');
  const stage = root.querySelector('.stage');
  const models = root.querySelector('.models');
  const tasks = root.querySelectorAll('[data-task]');
  // Model order follows the columns in each comparison row in figs.pptx.
  const edits = ['BAGEL', 'SpatialEdit-16B', 'Qwen-Image-Edit', 'SenseNova-U1', 'GPT-Image-2.5'];
  const patterns = ['InstanceDiffusion', 'EliGen', 'MIGC', 'ConsistCompose', 'MetaPoint', 'SenseNova-U1'];
  const rows = {
    editing: [
      ['postcard', edits], ['spices', edits], ['plush', ['OmniGen2', ...edits.slice(0, 4)]]
    ],
    generation: [['doughnuts', patterns], ['stones', patterns], ['macaron-type', patterns]]
  };
  let task = 'editing';
  let index = 0;
  let selected = 'SenseNova-U1';

  function panel(label, url) {
    const card = document.createElement('figure');
    const link = document.createElement('a');
    link.href = url;
    link.target = '_blank';
    link.rel = 'noopener';
    link.title = 'Open original image';
    const image = new Image();
    image.alt = label;
    image.loading = 'lazy';
    image.src = url;
    link.append(image);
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
    stage.classList.toggle('editing', !!item.source);
    const slot = document.createElement('div');
    slot.setAttribute('aria-live', 'polite');
    stage.replaceChildren(slot, panel('PreciseGen', 'assets/examples/' + item.result[0]));
    if (item.source) stage.prepend(panel('Input', 'assets/examples/' + item.source[0]));
    function choose(method) {
      selected = method;
      for (const button of models.children) button.setAttribute('aria-pressed', button.textContent === method);
      slot.replaceChildren(panel(method, 'assets/comparison/' + name + '-' + methods.indexOf(method) + '.png'));
    }
    models.replaceChildren(...methods.map(method => {
      const button = document.createElement('button');
      button.textContent = method;
      button.onclick = () => choose(method);
      return button;
    }));
    choose(methods.includes(selected) ? selected : 'SenseNova-U1');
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
})();
