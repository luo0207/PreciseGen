(() => {
  const file = image => 'assets/examples/' + image[0];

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
    img.src = file(image);
    frame.replaceChildren(img);
    for (const [left, top, width, height, label] of boxes) {
      const box = document.createElement('span');
      box.className = 'region';
      box.style.cssText = 'left:' + left + '%;top:' + top + '%;width:' + width + '%;height:' + height + '%';
      if (label && boxes.length <= 6) {
        const tag = document.createElement('b');
        tag.textContent = label;
        box.append(tag);
      }
      frame.append(box);
    }
    return frame;
  }

  function figure(image, title, alt, boxes) {
    const card = document.createElement('figure');
    const caption = document.createElement('figcaption');
    const name = document.createElement('strong');
    name.textContent = title;
    caption.append(name, original(image, 'Original size'));
    card.append(picture(image, alt, boxes), caption);
    if (boxes.length > 6 && boxes.length <= 12) {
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
    // An intermediate resize box is also the starting point of the move.
    const sameBox = (a, b) => a && b && a.every((n, i) => n === b[i]);
    const intermediate = box => operations.some(([op, , dest]) => op === 'Resize' && sameBox(box, dest))
      && operations.some(([op, start]) => op === 'Move' && sameBox(box, start));
    for (const [op, from, to] of operations) {
      if (!input) {
        if (to && !intermediate(to)) rect(op, to, 'result');
        continue;
      }
      if (from && !intermediate(from)) rect(op, from, 'source');
      if (['Move', 'Resize', 'Add'].includes(op)) rect(op, to, 'target');
      if (op === 'Move' || op === 'Delete') {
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
      const [x,y,w] = intermediate(from) ? to : from || to;
      const label = document.createElement('span');
      label.className = 'op-label';
      label.dataset.op = op;
      label.textContent = op;
      label.style.left = 'clamp(2.1em,' + (x+w/2) + '%,calc(100% - 2.1em))';
      label.style.top = y + '%';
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

  function gallery(id, items) {
    const editing = id === 'editing';
    const root = document.getElementById(id);
    const select = selector => root.querySelector(selector);
    const stage = select('.stage');
    const plan = select('.plan');
    const compare = select('.compare');
    const group = item => editing ? item.category : item.title;
    let index = 0;
    let split = false;
    const groups = [...new Set(items.map(group))];
    const choices = groups.map(label => {
      const btn = document.createElement('button');
      btn.textContent = label;
      btn.onclick = () => {
        index = items.findIndex(item => group(item) === label);
        render();
      };
      select('.choices').append(btn);
      return btn;
    });

    function togglePlan(active) {
      stage.classList.toggle('planned', active);
      plan.setAttribute('aria-pressed', active);
      plan.textContent = active ? 'Hide Plan' : 'Show Plan';
    }
    plan.onclick = () => togglePlan(!stage.classList.contains('planned'));

    function render() {
      const item = items[index];
      choices.forEach((btn, i) => btn.setAttribute('aria-pressed', groups[i] === group(item)));
      plan.hidden = editing ? !item.operations.length : !item.plan.length;
      if (plan.hidden) togglePlan(false);
      if (!editing) {
        stage.classList.toggle('portrait', item.result[2] > item.result[1]);
        stage.replaceChildren(figure(item.result, item.title, item.title, item.plan));
        return;
      }
      const siblings = items.filter(other => group(other) === group(item));
      const number = siblings.length > 1 ? (siblings.indexOf(item) + 1) + ' / ' + siblings.length + ' · ' : '';
      select('.case-bar p').textContent = number + item.instruction;
      stage.classList.toggle('split', split);
      compare.setAttribute('aria-pressed', split);
      compare.textContent = split ? 'View side by side' : 'Compare with slider';
      if (split) stage.replaceChildren(slider(item));
      else stage.replaceChildren(
        figure(item.source, 'Input', 'Input for ' + item.name, []),
        figure(item.result, 'PreciseGen', item.instruction, [])
      );
      const frames = stage.querySelectorAll('.picture');
      annotate(frames[split ? 1 : 0], item.operations, true);
      annotate(frames[split ? 0 : 1], item.operations, false);
      const note = document.createElement('p');
      note.className = 'plan-note';
      note.textContent = (item.illustrative ? 'Illustrative annotations · ' : '') +
        (item.operations.some(([op]) => ['Move', 'Resize', 'Add'].includes(op))
          ? 'Input: solid boxes mark original regions, dashed boxes mark targets.' : 'Highlighted regions show the requested edits.');
      stage.append(note);
    }
    if (editing) {
      compare.onclick = () => { split = !split; render(); };
      const step = delta => {
        index = (index + delta + items.length) % items.length;
        render();
      };
      select('.prev').onclick = () => step(-1);
      select('.next').onclick = () => step(1);
    }
    render();
  }
  gallery('editing', preciseExamples.editing);
  gallery('generation', preciseExamples.generation);
})();
