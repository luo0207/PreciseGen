const planViews = (() => {
  const file = image => 'assets/examples/' + image[0];

  // Keep URLs, not decoded bitmaps, for the full gallery.
  const pending = new Set();
  const ready = new Set();
  let busy = false;
  let started = false;
  function enqueue(url) {
    if (!ready.has(url)) pending.add(url);
  }
  function panels() {
    return [...document.querySelectorAll('.stage img[data-original]')];
  }
  async function advance() {
    if (!started || busy || document.hidden || !pending.size) return;
    const displayed = panels().filter(img => pending.has(img.dataset.original));
    const visible = displayed.find(img => {
      const rect = img.getBoundingClientRect();
      return rect.bottom > 0 && rect.top < innerHeight;
    });
    const url = (visible || displayed[0])?.dataset.original || pending.values().next().value;
    busy = true;
    pending.delete(url);
    try {
      const full = new Image();
      full.fetchPriority = 'low';
      full.src = url;
      await full.decode();
      ready.add(url);
      for (const img of panels()) {
        if (img.dataset.original === url) {
          img.onerror = null;
          img.src = url;
        }
      }
    } catch {
      // Leave the preview in place. Revisiting the case can retry the original.
    } finally {
      busy = false;
      setTimeout(advance, 250);
    }
  }
  for (const item of Object.values(preciseExamples).flat()) {
    for (const image of [item.source, item.second, item.result]) {
      if (image) enqueue(file(image));
    }
  }
  window.addEventListener('load', () => {
    started = true;
    advance();
  });
  document.addEventListener('visibilitychange', advance);

  function loadPreview(img, url) {
    img.dataset.original = url;
    if (ready.has(url)) {
      img.src = url;
      return;
    }
    enqueue(url);
    if (started && !busy) queueMicrotask(advance);
    img.decoding = 'async';
    img.onerror = () => {
      img.onerror = null;
      img.src = url;
    };
    img.src = url.replace('assets/', 'assets/previews/') + '.webp';
  }

  function warm(button, urls) {
    const preload = () => {
      if (navigator.connection?.saveData) return;
      for (const url of urls()) {
        if (ready.has(url)) continue;
        const img = new Image();
        img.fetchPriority = 'low';
        loadPreview(img, url);
      }
    };
    button.addEventListener('pointerenter', preload);
    button.addEventListener('focus', preload);
  }

  function original(image, label) {
    const link = document.createElement('a');
    link.href = file(image);
    link.target = '_blank';
    link.rel = 'noopener';
    link.textContent = label + ' · ' + image[1] + ' × ' + image[2] + ' ↗';
    return link;
  }

  function picture(image, alt, boxes, interactive = true) {
    const frame = interactive ? original(image, alt) : document.createElement('div');
    frame.className = 'picture';
    const img = new Image(image[1], image[2]);
    img.alt = alt;
    img.loading = 'lazy';
    loadPreview(img, file(image));
    frame.replaceChildren(img);
    drawBoxes(frame, boxes);
    return frame;
  }

  function drawBoxes(frame, boxes) {
    const colors = ['#39efd5', '#ffad42', '#c0a2ff', '#57c5ff', '#ff7699', '#b4ed55'];
    const labels = [...new Set(boxes.map(box => box[4]))];
    for (const [i, [left, top, width, height, label]] of boxes.entries()) {
      const box = document.createElement('span');
      box.className = 'region';
      box.style.cssText = 'left:' + left + '%;top:' + top + '%;width:' + width + '%;height:' + height + '%';
      const colorIndex = (labels.length === 1 ? i : labels.indexOf(label)) % colors.length;
      if (frame.classList.contains('layout')) {
        box.style.color = ['#198777', '#bb7027', '#8260bc', '#2881b9', '#bd4961', '#709238'][colorIndex];
        box.style.borderColor = 'currentColor';
      } else box.style.borderColor = colors[colorIndex];
      if (label && (boxes.length <= 6 || (frame.classList.contains('layout') && labels.length > 1 && height >= 7 && width >= 10))) {
        const tag = document.createElement('b');
        tag.textContent = label;
        box.append(tag);
      }
      frame.append(box);
    }
  }

  function layoutFigure(item) {
    const layout = document.createElement('figure');
    const frame = document.createElement('div');
    frame.className = 'picture layout';
    frame.style.aspectRatio = item.result[1] + ' / ' + item.result[2];
    frame.setAttribute('role', 'img');
    frame.setAttribute('aria-label', item.title + ' layout');
    drawBoxes(frame, item.plan);
    const label = document.createElement('figcaption');
    const title = document.createElement('strong');
    title.textContent = 'Layout';
    label.append(title);
    layout.append(frame, label);
    return layout;
  }

  function generationPair(item) {
    return [layoutFigure(item), figure(item.result, 'PreciseGen', item.caption, item.plan)];
  }

  function figure(image, title, alt, boxes) {
    const card = document.createElement('figure');
    const caption = document.createElement('figcaption');
    const name = document.createElement('strong');
    name.textContent = title;
    caption.append(name, original(image, 'Original size'));
    card.append(picture(image, alt, boxes), caption);
    if (boxes.length > 6 && boxes.length <= 18 && new Set(boxes.map(box => box[4])).size <= 3) {
      const counts = new Map();
      for (const box of boxes) counts.set(box[4], (counts.get(box[4]) || 0) + 1);
      const legend = document.createElement('p');
      legend.className = 'legend';
      legend.textContent = [...counts].map(([name, n]) => n + ' × ' + name).join('   ·   ');
      card.append(legend);
    }
    return card;
  }

  // Coordinates are percentages of the unmodified slide image.
  // Each operation has a name, an initial box and a destination box.
  function annotate(frame, operations, input) {
    const layer = document.createElement('span');
    layer.className = 'operations';
    const rect = (op, bounds, style) => {
      const [x, y, w, h] = bounds;
      const box = document.createElement('span');
      box.className = 'mark ' + style;
      box.dataset.op = op;
      box.style.cssText = 'left:' + x + '%;top:' + y + '%;width:' + w + '%;height:' + h + '%';
      layer.append(box);
    };
    for (const [op, from, to] of operations) {
      if (!input) {
        if (to) rect(op, to, 'result');
        continue;
      }
      if (from) rect(op, from, 'source');
      if (op.includes('Move') || op === 'Resize' || op === 'Add') rect(op, to, 'target');
      if (op.includes('Move') || op === 'Delete') {
        const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
        svg.setAttribute('viewBox','0 0 100 100');
        svg.setAttribute('preserveAspectRatio','none');
        svg.dataset.op = op;
        const [x,y,w,h] = from;
        const line = document.createElementNS(svg.namespaceURI, 'path');
        if (op === 'Delete') {
          line.setAttribute('d', 'M'+(x+w*.2)+' '+(y+h*.23)+'l'+w*.6+' '+h*.54+'m0 -'+h*.54+'l-'+w*.6+' '+h*.54);
        } else {
          const ax=x+w/2, ay=y+h/2, bx=to[0]+to[2]/2, by=to[1]+to[3]/2;
          const angle=Math.atan2(by-ay,bx-ax)*180/Math.PI;
          line.setAttribute('d', 'M0 0H'+Math.hypot(bx-ax,by-ay)+'m-2 -2.4 2 2.4 -2 2.4');
          line.setAttribute('transform','translate('+ax+' '+ay+') rotate('+angle+')');
        }
        svg.append(line);
        layer.append(svg);
      }
    }
    if (input) for (const [op, from, to] of operations) {
      const [x,y,w] = from || to;
      const label = document.createElement('span');
      label.className = 'op-label';
      label.dataset.op = op;
      label.textContent = op;
      if (op === 'Resize + Move') label.classList.add('combined');
      const edge = op === 'Resize + Move' ? '4em' : '2.4em';
      label.style.left = 'clamp(' + edge + ',' + (x+w/2) + '%,calc(100% - ' + edge + '))';
      label.style.top = 'max(2em,' + y + '%)';
      layer.append(label);
    }
    frame.append(layer);
  }

  function slider(item) {
    const card = document.createElement('figure');
    const viewport = document.createElement('div');
    viewport.className = 'viewport';
    const left = picture(item.source, 'Input', [], false);
    left.classList.add('before');
    const right = picture(item.result, 'Edited result', [], false);
    const divider = document.createElement('span');
    divider.className = 'divider';
    const range = document.createElement('input');
    range.type = 'range';
    range.setAttribute('aria-label', 'Reveal input on the left and edited image on the right');
    const move = () => viewport.style.setProperty('--cut', range.value + '%');
    range.oninput = move;
    move();
    viewport.append(right, left, divider, range);
    const links = document.createElement('figcaption');
    links.append(original(item.source, 'Input'), original(item.result, 'Edited'));
    card.append(viewport, links);
    return card;
  }

  function bindPlanSwitch(plan, stage) {
    function setActive(active) {
      stage.classList.toggle('planned', active);
      plan.setAttribute('aria-checked', active);
      plan.querySelector('span').textContent = active ? 'ON' : 'OFF';
    }
    setActive(plan.getAttribute('aria-checked') === 'true');
    plan.onclick = () => setActive(!stage.classList.contains('planned'));
    return setActive;
  }

  function gallery(id, items) {
    const editing = id === 'editing';
    const root = document.getElementById(id);
    const select = selector => root.querySelector(selector);
    const stage = select('.stage');
    const plan = select('.plan');
    const compare = select('.compare');
    const group = item => item.category;
    let index = 0;
    let split = false;
    const groups = [...new Set(items.map(group))];
    const urls = item => [item.source, item.second, item.result].filter(Boolean).map(file);
    warm(select('.next'), () => urls(items[(index + 1) % items.length]));
    warm(select('.prev'), () => urls(items[(index + items.length - 1) % items.length]));
    const choices = groups.map(label => {
      const btn = document.createElement('button');
      btn.textContent = label;
      warm(btn, () => urls(items.find(item => group(item) === label)));
      btn.onclick = () => {
        index = items.findIndex(item => group(item) === label);
        render();
      };
      select('.choices').append(btn);
      return btn;
    });

    bindPlanSwitch(plan, stage);

    function render() {
      const item = items[index];
      choices.forEach((btn, i) => btn.setAttribute('aria-pressed', groups[i] === group(item)));
      plan.hidden = editing && !item.operations.length;
      const siblings = items.filter(other => group(other) === group(item));
      const number = siblings.length > 1 ? (siblings.indexOf(item) + 1) + ' / ' + siblings.length + ' · ' : '';
      const caption = select('.case-bar p');
      const text = editing ? item.instruction : item.caption;
      const amount = editing && text.match(/\b(?:twice|1\.5 times|one-third|two-thirds|full width)\b/);
      if (amount) {
        const emphasis = document.createElement('strong');
        emphasis.textContent = amount[0];
        caption.replaceChildren(number + text.slice(0, amount.index), emphasis,
          text.slice(amount.index + amount[0].length));
      } else caption.textContent = number + text;
      if (!editing) {
        stage.replaceChildren(...generationPair(item));
        return;
      }
      compare.hidden = Boolean(item.second);
      if (item.second) split = false;
      stage.classList.toggle('split', split);
      compare.setAttribute('aria-pressed', split);
      compare.textContent = split ? 'View side by side' : 'Compare with slider';
      if (split) stage.replaceChildren(slider(item));
      else stage.replaceChildren(
        figure(item.source, 'Input', 'Input for ' + item.name, []),
        figure(item.result, 'PreciseGen', item.instruction, [])
      );
      const frames = stage.querySelectorAll('.picture');
      if (item.second) {
        const references = document.createElement('div');
        references.className = 'references';
        references.append(figure(item.source, 'Input 1', 'Plush toy', []),
          figure(item.second, 'Input 2', 'Paddle', []));
        frames[0].closest('figure').replaceWith(references);
      } else {
        annotate(frames[split ? 1 : 0], item.operations, true);
      }
      annotate(frames[split ? 0 : 1], item.operations, false);
    }
    if (editing) compare.onclick = () => { split = !split; render(); };
    const step = delta => {
      index = (index + delta + items.length) % items.length;
      render();
    };
    select('.prev').onclick = () => step(-1);
    select('.next').onclick = () => step(1);
    render();
  }
  gallery('editing', preciseExamples.editing);
  gallery('generation', preciseExamples.generation);
  return { enqueue, loadPreview, warm, bindPlanSwitch, layoutFigure, drawBoxes, annotate };
})();
