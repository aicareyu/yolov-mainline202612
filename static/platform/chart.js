'use strict';
// Platform.lines(): a small line chart with a legend, direct labels, and values under the pointer.
(function(){
  const {node, colour} = Platform, SVG = 'http://www.w3.org/2000/svg';
  const HEIGHT = 240, LEFT = 46, RIGHT = 84, TOP = 12, BOTTOM = 28;
  function draw(tag, attributes, text){
    const item = document.createElementNS(SVG, tag);
    Object.entries(attributes).forEach(([name, value]) => item.setAttribute(name, value));
    if(text != null) item.textContent = text;
    return item;
  }
  // Round steps: 1, 2, or 5 times a power of ten.
  function step(span, parts){
    const rough = span / parts, power = 10 ** Math.floor(Math.log10(rough));
    return [1, 2, 5, 10].map(factor => factor * power).find(value => value >= rough * 0.999);
  }
  // rows: [{x, key: value}], series: [{key, name}], max: fixed top or null, format: value => text
  Platform.lines = function(box, {rows, series, xName, max, format, label}){
    const width = Math.max(300, box.clientWidth || 800), svg = draw('svg', {viewBox:`0 0 ${width} ${HEIGHT}`, role:'img', 'aria-label':label});
    const values = rows.flatMap(row => series.map(item => row[item.key])).filter(Number.isFinite);
    if(!values.length){ box.replaceChildren(); return; }
    const first = rows[0].x, last = rows[rows.length - 1].x, high = max || Math.max(...values) || 1;
    const ySteps = step(high, 4), top = max || Math.ceil(high / ySteps) * ySteps;
    const x = value => last === first ? (LEFT + width - RIGHT) / 2 : LEFT + (value - first) / (last - first) * (width - LEFT - RIGHT);
    const y = value => TOP + (1 - value / top) * (HEIGHT - TOP - BOTTOM);
    for(let value = 0; value <= top * 1.001; value += ySteps){
      svg.append(draw('line', {class:value ? 'grid' : 'axis', x1:LEFT, x2:width - RIGHT, y1:y(value), y2:y(value)}),
        draw('text', {x:LEFT - 8, y:y(value) + 4, 'text-anchor':'end'}, format(value, true)));
    }
    const xSteps = Math.max(1, step(Math.max(1, last - first), Math.max(2, Math.floor(width / 130))));
    for(let value = Math.ceil(first / xSteps) * xSteps; value <= last; value += xSteps)
      svg.append(draw('text', {x:x(value), y:HEIGHT - 8, 'text-anchor':'middle'}, value));
    const cross = draw('line', {class:'cross', y1:TOP, y2:HEIGHT - BOTTOM, visibility:'hidden'});
    svg.append(cross);
    const labels = [], dots = series.map((item, index) => {
      const points = rows.filter(row => Number.isFinite(row[item.key]));
      svg.append(draw('path', {class:'line', stroke:colour(index), d:points.map((row, place) => (place ? 'L' : 'M') + x(row.x).toFixed(1) + ' ' + y(row[item.key]).toFixed(1)).join('')}));
      if(points.length) labels.push({name:item.name, at:y(points[points.length - 1][item.key]), x:x(points[points.length - 1].x)});
      const dot = draw('circle', {class:'dot', r:4.5, fill:colour(index), visibility:points.length === 1 ? 'visible' : 'hidden'});
      if(points.length === 1){ dot.setAttribute('cx', x(points[0].x)); dot.setAttribute('cy', y(points[0][item.key])); }
      svg.append(dot);
      return dot;
    });
    if(series.length > 1){
      labels.sort((a, b) => a.at - b.at).forEach((item, index) => { if(index) item.at = Math.max(item.at, labels[index - 1].at + 14); });
      labels.forEach(item => svg.append(draw('text', {x:item.x + 8, y:item.at + 4}, item.name)));
    }
    const tip = node('div', {className:'tip', hidden:true});
    const hide = () => { tip.hidden = true; cross.setAttribute('visibility', 'hidden'); if(rows.length > 1) dots.forEach(dot => dot.setAttribute('visibility', 'hidden')); };
    svg.onpointerleave = hide;
    svg.onpointermove = event => {
      const area = svg.getBoundingClientRect(), at = (event.clientX - area.left) / area.width * width;
      const row = rows.reduce((best, item) => Math.abs(x(item.x) - at) < Math.abs(x(best.x) - at) ? item : best);
      cross.setAttribute('x1', x(row.x)); cross.setAttribute('x2', x(row.x)); cross.setAttribute('visibility', 'visible');
      series.forEach((item, index) => {
        const shown = Number.isFinite(row[item.key]);
        dots[index].setAttribute('visibility', shown ? 'visible' : 'hidden');
        if(shown){ dots[index].setAttribute('cx', x(row.x)); dots[index].setAttribute('cy', y(row[item.key])); }
      });
      tip.replaceChildren(node('b', null, xName + ' ' + row.x), ...series.map(item => node('div', null, item.name + ' ' + (Number.isFinite(row[item.key]) ? format(row[item.key]) : 'not measured'))));
      tip.hidden = false;
      const place = x(row.x) / width * area.width;
      tip.style.left = (place + tip.offsetWidth + 24 > area.width ? place - tip.offsetWidth - 12 : place + 12) + 'px';
    };
    const legend = series.length > 1 ? node('div', {className:'legend'}, ...series.map((item, index) => {
      const mark = node('i'); mark.style.background = colour(index); return node('span', null, mark, item.name);
    })) : '';
    box.className = 'chart';
    box.replaceChildren(...[legend, svg, tip].filter(Boolean));
  };
})();
