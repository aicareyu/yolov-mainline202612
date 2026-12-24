'use strict';
// One evaluation: its numbers, and what the model found in each photo next to what is annotated.
(function(){
  const {$, say, call, post, node, row, button, number, count, percent} = Platform;
  const {score, share, plural, title, photosOf, badge} = Platform.evaluations;
  const API = '/training/evaluations', WAITING = {armed:'Waiting, because the camera line is armed.', inspecting:'Waiting for an inspection.'};
  const STATE = {right:'Right', wrong:'Wrong category', extra:'Not annotated', missed:'Missed', found:'Found'};
  const fail = error => say(error.message, true);
  let timer = null, shown = null, data = null, offset = 0, request = 0, group = '';

  async function show(id){
    clearTimeout(timer);
    if(shown !== id){ shown = id; offset = 0; group = ''; $('evaluationbeside').value = ''; $('evaluationphotos').replaceChildren(); }
    await load();
  }
  async function load(){
    const mine = ++request, id = shown;
    const query = new URLSearchParams({confidence:$('evaluationconfidence').value, offset:offset});
    if($('evaluationmistakes').checked) query.set('mistakes', '1');
    if($('evaluationbeside').value) query.set('beside', $('evaluationbeside').value);
    const found = (await call(API + '/' + encodeURIComponent(id) + '?' + query)).evaluation;
    if(mine !== request || $('view-evaluation').hidden) return;
    data = found;
    paint();
    if(data.status === 'completed' && group !== data.evaluation_id) await besides();
    if(data.status === 'queued' || data.status === 'running') timer = setTimeout(() => { if(!$('view-evaluation').hidden && shown === id) load().catch(fail); }, 1000);
  }
  async function besides(){
    group = data.evaluation_id;
    const list = data.kind === 'measure' ? (await call('/training/models/compare?' + new URLSearchParams({version_id:data.version_id, split:data.split}))).evaluations : [];
    const others = list.filter(item => item.model_id !== data.model_id);
    $('evaluationbeside').replaceChildren(new Option('No other model', ''), ...others.map(item => new Option(title(item), item.evaluation_id)));
    $('evaluationbesidelabel').hidden = !others.length;
  }
  function paint(){
    const done = data.status === 'completed', measured = data.kind === 'measure', state = data.progress || {};
    $('evaluationmodel').textContent = title(data); $('evaluationmodel').href = '#model/' + data.model_id;
    $('evaluationname').textContent = measured ? 'Evaluation' : 'Trial';
    $('evaluationabout').textContent = photosOf(data) + '. Started by ' + data.created_by + ', ' + Platform.when(data.created_at) + '.';
    $('evaluationstatus').replaceChildren(badge(data));
    $('evaluationerror').hidden = !(data.error || data.problem); $('evaluationerror').textContent = data.error || data.problem || '';
    $('evaluationwork').hidden = done || data.status === 'failed' || data.status === 'cancelled';
    $('evaluationdoing').textContent = data.status === 'queued' ? 'Waiting for its turn. A running training is finished first.'
      : WAITING[state.waiting] || (state.phase === 'checking' ? 'Photo ' + count(state.step + 1) + ' of ' + count(state.steps) : 'Loading the model');
    $('evaluationbar').max = data.images; $('evaluationbar').value = state.phase === 'checking' ? state.step : 0;
    $('evaluationstop').hidden = !Platform.canEdit || !!data.request;
    const detail = done && !data.problem;
    $('evaluationscores').hidden = !(done && measured); $('evaluationcontrols').hidden = $('evaluationpictures').hidden = !detail;
    $('evaluationcounts').hidden = !(detail && measured);
    $('evaluationmistakeslabel').hidden = !measured;
    if(done && measured) numbers();
    if(detail && measured) tables();
    if(detail) pictures();
  }
  function numbers(){
    $('evaluationnumbers').replaceChildren(number('mAP50-95', score(data.map)), number('mAP50', score(data.map50)), number('mAP75', score(data.map75)),
      number('Time per photo', data.milliseconds.toFixed(0) + ' ms', 'on this computer'));
    const notes = [], seen = data.seen_in_training;
    if(seen) notes.push(['The model was trained with ' + count(seen) + ' of these ' + plural(data.images, 'photo', 'photos') + '. The result is better than it would be on new photos.', true]);
    else if(seen === null) notes.push(['It is not known which photos this model was trained with. If these were among them, the result is too good.', true]);
    if(data.split === 'val' && !seen) notes.push(['Training chose its best epoch with validation photos, so test photos give a fairer result.']);
    if(data.images < 30) notes.push(['With only ' + plural(data.images, 'photo', 'photos') + ', small differences are chance.']);
    $('evaluationnotes').replaceChildren(...notes.map(([text, warning]) => node('li', {className:warning ? 'warning-text' : ''}, text)));
  }
  function tables(){
    const c = data.counts, names = data.categories, last = names.length;
    $('evaluationfound').replaceChildren(number('Precision', share(c.precision) || 'None', count(c.right) + ' of ' + count(c.found) + ' found are right'),
      number('Recall', share(c.recall) || 'None', count(c.right) + ' of ' + count(c.annotated) + ' annotated were found'),
      number('Missed', count(c.missed)), number('Wrong category', count(c.wrong)), number('Not annotated', count(c.extra)),
      number('Photos without a mistake', count(c.photos_without_mistake), 'of ' + count(data.images)));
    $('evaluationcategories').replaceChildren(...names.map((name, index) => { const line = c.categories[index], ap = data.category_scores[index];
      return row([name, [count(line.annotated), 'num'], [count(line.found), 'num'], [share(line.precision), 'num'], [share(line.recall), 'num'], [score(ap.map50), 'num'], [score(ap.map), 'num']]); }));
    $('evaluationmatrixhead').replaceChildren(node('th', {scope:'col'}, 'Annotated as'), ...names.map(name => node('th', {className:'num', scope:'col'}, 'Found as ' + name)), node('th', {className:'num', scope:'col'}, 'Missed'));
    $('evaluationmatrix').replaceChildren(...c.matrix.map((line, real) => node('tr', null, node('th', {scope:'row'}, real === last ? 'Not annotated' : names[real]),
      ...line.map((value, found) => node('td', {className:'num ' + (real === found && real !== last ? 'agree' : value && !(real === last && found === last) ? 'differ' : '')}, real === last && found === last ? '' : count(value))))));
  }

  // Photos -------------------------------------------------------------------
  const nameOf = index => index === null ? '' : data.categories[index];
  function label(box){
    if(box.state === 'missed') return nameOf(box.truth) + ' missed';
    const text = nameOf(box.found) + ' ' + percent(box.score, 1);
    return box.state === 'wrong' ? text + ', annotated as ' + nameOf(box.truth) : box.state === 'extra' ? text + ', not annotated' : text;
  }
  function picture(photo, boxes, names){
    const make = (tag, values, text) => { const part = document.createElementNS('http://www.w3.org/2000/svg', tag); Object.entries(values).forEach(([name, value]) => part.setAttribute(name, value)); if(text) part.textContent = text; return part; };
    const svg = make('svg', {viewBox:'0 0 ' + photo.width + ' ' + photo.height, 'aria-hidden':'true'}), size = Math.max(photo.width, photo.height) / 70;
    boxes.forEach(box => {
      const [x1, y1, x2, y2] = box.box.map((value, index) => value * (index % 2 ? photo.height : photo.width));
      const shape = make('rect', {class:'mark ' + box.state, x:x1, y:y1, width:Math.max(0, x2 - x1), height:Math.max(0, y2 - y1)});
      shape.append(make('title', {}, label(box))); svg.append(shape);
      const late = x1 > photo.width * 0.65;  // The label would leave the photo on the right.
      if(names) svg.append(make('text', {class:'marktext', x:late ? x2 : x1, 'text-anchor':late ? 'end' : 'start', y:Math.max(size, y1 - size / 4), 'font-size':size}, label(box)));
    });
    const image = node('img', {src:API + '/' + data.evaluation_id + '/photos/' + photo.number, loading:'lazy', alt:photo.name});
    image.style.aspectRatio = photo.width + ' / ' + photo.height;
    return node('span', {className:'preview photo'}, image, svg);
  }
  function facts(boxes){
    const counts = {}; boxes.forEach(box => { counts[box.state] = (counts[box.state] || 0) + 1; });
    if(data.kind !== 'measure') return plural(boxes.length, 'part found', 'parts found');
    return Object.keys(STATE).filter(state => counts[state]).map(state => count(counts[state]) + ' ' + STATE[state].toLowerCase()).join(', ') || 'Nothing annotated or found';
  }
  function pictures(){
    const other = $('evaluationbeside').selectedOptions[0], besideName = other && other.value ? other.textContent : '';
    $('evaluationlegend').replaceChildren(...(data.kind === 'measure' ? ['right','wrong','extra','missed'] : ['found']).map(state => node('span', null, node('i', {className:'key ' + state}), STATE[state])));
    $('evaluationphotos').className = 'photos' + (besideName ? ' two' : '');
    $('evaluationphotos').replaceChildren(...data.photos.map(photo => {
      const side = (boxes, name) => node('div', null, name ? node('small', null, name) : '', enlarge(photo, boxes, name), node('small', null, facts(boxes)));
      return node('div', {className:'photocard'}, node('b', {title:photo.name}, Platform.short(photo.name, 48)),
        node('div', {className:'sides'}, side(photo.boxes, besideName ? title(data) : ''), photo.beside ? side(photo.beside, besideName) : ''));
    }));
    $('evaluationnone').hidden = !!data.photos.length;
    $('evaluationpages').hidden = data.total <= data.photos.length;
    $('evaluationprevious').disabled = !offset; $('evaluationnext').disabled = offset + data.photos.length >= data.total;
    $('evaluationrange').textContent = data.total ? count(offset + 1) + ' to ' + count(offset + data.photos.length) + ' of ' + count(data.total) : '';
  }
  function enlarge(photo, boxes, name){
    const item = button('', () => {
      $('phototitle').textContent = photo.name; $('photofacts').textContent = (name ? name + ': ' : '') + facts(boxes);
      $('photolarge').replaceChildren(picture(photo, boxes, true)); $('photodialog').showModal();
    }, 'Enlarge ' + photo.name, 'open');
    item.append(picture(photo, boxes, false));
    return item;
  }

  Platform.view('evaluation', {needsProject:true, under:'models', show:show, leave(){ clearTimeout(timer); return true; }});
  const changed = () => { offset = 0; load().catch(fail); };
  $('evaluationconfidence').oninput = () => { $('evaluationconfidencevalue').textContent = percent($('evaluationconfidence').value, 1); };
  $('evaluationconfidence').onchange = $('evaluationmistakes').onchange = $('evaluationbeside').onchange = changed;
  const turn = step => { offset = Math.max(0, offset + step * 24); load().then(() => $('evaluationpictures').scrollIntoView()).catch(fail); };
  $('evaluationprevious').onclick = () => turn(-1); $('evaluationnext').onclick = () => turn(1);
  $('evaluationstop').onclick = async () => { try{ await post(API + '/' + shown + '/stop', {confirm:true}); await load(); }catch(error){ fail(error); } };
  $('photoclose').onclick = () => $('photodialog').close();
})();
