'use strict';
// The Annotation Studio: one image at a time. Edits change `shapes`, and save() sends what differs from `saved`.
(function(){
  const {$, say, call, send, post, node, button, count, ask} = Platform, S = AnnotationShapes;
  const STATUS = {draft:'Needs review', correction:'Needs correction', accepted:'Accepted', rejected:'Rejected'};
  const HANDLES = {nw:[0,0], n:[.5,0], ne:[1,0], e:[1,.5], se:[1,1], s:[.5,1], sw:[0,1], w:[0,.5]};
  const CURSORS = {nw:'nwse-resize', se:'nwse-resize', ne:'nesw-resize', sw:'nesw-resize', n:'ns-resize', s:'ns-resize', e:'ew-resize', w:'ew-resize'};
  const HINTS = {
    select:'Click an annotation to select it. Then drag it, drag one of its points, or choose another category.',
    box:'Drag to draw a box.', polygon:'Click to add points. Click the first point or press Enter to finish.', pan:'Drag to move the image.',
    include:'Click on the object. Right-click on what does not belong to it.', exclude:'Click on what does not belong to the object.', area:'Drag a box around the object.'};
  const ASSIST_TOOLS = ['include','exclude','area'], SAVE_DELAY = 700, RETRY_DELAY = 5000;
  const canvas = $('studiocanvas');

  let info = null, picture = null, classes = [], editable = false, request = 0;
  let shapes = new Map(), saved = new Map();
  const history = new S.History();
  let view = {scale:1, x:0, y:0}, tool = 'select', selected = null, vertex = -1, current = '';
  let drag = null, drawing = [], pointer = null, space = false, fitted = true;
  const hidden = new Set(), hiddenClasses = new Set(), masks = new Map();
  let review = null, reviewRequest = 0;
  let saving = null, timer = null, problem = null;
  let helper = null, prompts = null;

  const W = () => info.image.width, H = () => info.image.height;
  const changes = () => info ? S.changes(saved, shapes) : [];
  const imageUrl = path => '/annotation/images/' + encodeURIComponent(info.image.image_id) + path;
  const rowOf = id => saved.has(id) ? saved.get(id).row : null;
  // A shape with unsaved changes will be a draft once it is saved.
  const statusOf = id => { const old = saved.get(id); return old && S.sameShape(old.shape, shapes.get(id)) ? (old.row.needs_correction ? 'correction' : old.row.status) : 'draft'; };
  const colourOf = name => Platform.colour(classes.findIndex(item => item.class_name === name));
  const visible = id => !hidden.has(id) && !hiddenClasses.has(shapes.get(id).class_name);
  const fail = error => say(error.message, true);

  // Opening -----------------------------------------------------------------
  async function show(datasetId, imageId, filter){
    const mine = ++request;
    if(filter != null){ $('studiofilter').value = filter; if($('studiofilter').selectedIndex < 0) $('studiofilter').value = ''; }
    $('studiopick').hidden = !!datasetId; $('studio').hidden = !datasetId;
    if(!datasetId) return pick();
    if(!imageId) return openFirst(datasetId);
    const data = await call('/annotation/images/' + encodeURIComponent(imageId) + '/studio?state=' + $('studiofilter').value);
    if(mine !== request) return;
    const same = info && info.image.image_id === data.image.image_id;
    info = data; classes = data.classes;
    editable = Platform.canEdit && data.dataset.status !== 'archived' && data.dataset.status !== 'copying';
    saved = new Map(); shapes = new Map();
    data.annotations.forEach(row => { const shape = S.shapeOf(row); saved.set(row.annotation_id, {shape:shape, revision:row.revision, row:row}); shapes.set(row.annotation_id, shape); });
    history.clear(); hidden.clear(); masks.clear(); drag = null; drawing = []; problem = null; clearTimeout(timer);
    clearPrompts();
    if(!same || !shapes.has(selected)) selected = null;
    vertex = -1;
    if(!classes.some(item => item.class_name === current)) current = classes.length ? classes[0].class_name : '';
    if(!editable && tool !== 'pan') tool = 'select';
    if(!same){ picture = null; fitted = true; review = null; }
    paint();
    loadReview();
    if(!same) load(mine);
    if(!helper) loadHelper();
  }
  function load(mine){
    const next = new Image();
    next.onload = () => {
      if(mine !== request) return;
      picture = next;
      if(fitted) fit(); else draw();
      if(info.next) new Image().src = '/annotation/images/' + encodeURIComponent(info.next) + '/file';
    };
    next.onerror = () => { if(mine === request) say('The image file could not be opened.', true); };
    next.src = imageUrl('/file');
  }
  async function pick(){
    info = null;
    const items = (await call('/annotation/datasets/summary')).datasets.filter(item => item.status === 'active' && item.images);
    $('studionone').hidden = !!items.length;
    $('studiodatasets').replaceChildren(...items.map(item => node('a', {className:'pick', href:'#studio/' + item.dataset_id},
      node('b', null, item.name), node('span', null, count(item.images) + ' images, ' + count(item.pending_annotations) + ' annotations to review'))));
  }
  async function openFirst(datasetId){
    const found = (await call('/annotation/datasets/' + encodeURIComponent(datasetId) + '/browse?limit=1&state=' + $('studiofilter').value)).images;
    if(!found.length && $('studiofilter').value){ $('studiofilter').value = ''; say('No image has that status now. Showing all images.'); return openFirst(datasetId); }
    if(!found.length){ say('This dataset has no images.', true); return Platform.go('dataset/' + datasetId); }
    window.history.replaceState(null, '', '#studio/' + datasetId + '/' + found[0].image_id);
    Platform.go('studio/' + datasetId + '/' + found[0].image_id);
  }
  const step = id => { if(id) location.hash = '#studio/' + info.dataset.dataset_id + '/' + id; };

  // Saving --------------------------------------------------------------------
  function edited(){ problem = null; clearTimeout(timer); timer = setTimeout(save, SAVE_DELAY); paint(); }
  // Saves until nothing differs. Resolves to false when something could not be saved.
  function save(){
    clearTimeout(timer);
    if(!saving) saving = run().finally(() => { saving = null; if(info) paintBar(); });
    return saving;
  }
  async function run(){
    let list;
    while((list = changes()).length){
      paintBar(true);
      const image = info.image.image_id, sent = new Map(shapes);
      try{
        const rows = (await post(imageUrl('/changes'), {changes:list})).annotations;
        if(!info || info.image.image_id !== image) return true;
        problem = null; accept(rows, sent);
      }catch(error){
        problem = error;
        if(!error.status) timer = setTimeout(save, RETRY_DELAY);  // The application did not answer.
        return false;
      }
    }
    return true;
  }
  function accept(rows, sent){
    saved = S.merge(saved, shapes, sent, rows);
    Platform.flow.soon();
    if(selected && !shapes.has(selected)) selected = null;
    paint();
    loadReview();
  }
  // Saves first, so a decision is about what is stored.
  async function sendStatus(id, action, comment){
    if(!(await save())) throw problem;
    if(!saved.has(id)) return;
    const sent = new Map(shapes);
    accept((await post(imageUrl('/changes'), {changes:[{action:action, annotation_id:id, revision:saved.get(id).revision, comment:comment}]})).annotations, sent);
  }
  async function setStatus(action){
    if(!selected || !editable) return;
    try{ await sendStatus(selected, action); }
    catch(error){ problem = error; paint(); }
  }

  // Review ----------------------------------------------------------------------
  async function loadReview(){
    const mine = ++reviewRequest;
    try{
      const data = await call(imageUrl('/review'));
      if(mine !== reviewRequest) return;
      review = data;
    }catch(error){ if(mine !== reviewRequest) return; review = {error:error.message, history:[], total:0}; }
    paintReview();
  }
  const DONE = {created:'Drawn', edited:'Edited', accepted:'Accepted', rejected:'Rejected', deleted:'Deleted', undeleted:'Put back', copied:'Copied from another dataset',
    reopened:'Marked as corrected', corrected:'Image marked as corrected', needs_correction:'Needs correction', commented:'Comment'};
  function paintReview(){
    const flagged = !!review && review.needs_correction;
    $('studioreviewactions').hidden = !editable;
    $('studiocomment').textContent = selected ? 'Comment on ' + shapes.get(selected).class_name : 'Comment on image';
    $('studioimagereturn').hidden = flagged; $('studioimagereopen').hidden = !flagged;
    $('studioflag').hidden = !flagged;
    const history = review ? review.history : [];
    if(flagged){
      const reason = history.find(item => item.action === 'needs_correction' && !item.annotation_id);
      $('studioflag').textContent = 'This image needs correction' + (reason ? ': ' + reason.detail : '.');
    }
    $('studiohistory').replaceChildren(...history.map(item => {
      const shape = item.annotation_id && shapes.get(item.annotation_id), name = item.class_name || (shape && shape.class_name);
      const title = (item.action === 'created' && item.source !== 'manual' ? (item.source === 'import' ? 'Imported' : item.source === 'sam2-auto' ? 'Annotated by SAM2 from samples' : 'Added from ' + item.source.toUpperCase()) : DONE[item.action] || Platform.words(item.action))
        + (item.times > 1 ? ' ' + count(item.times) + ' times' : '');
      return node('li', null, node('b', null, title), ' ',
        shape ? button(name, () => { selected = item.annotation_id; vertex = -1; setTool('select'); }, 'Select ' + name) : name || (item.annotation_id ? 'a deleted annotation' : ''),
        item.detail ? node('p', null, item.detail) : '', node('small', null, [item.actor, Platform.when(item.at)].filter(Boolean).join(', ')));
    }));
    const more = review && review.total > history.length;
    $('studiohistorynote').hidden = !(review && (review.error || more || !history.length));
    $('studiohistorynote').textContent = !review ? '' : review.error ? review.error : more ? 'Only the newest ' + count(history.length) + ' entries are shown. The full history can be downloaded from the dataset page.' : 'Nothing recorded yet.';
  }
  const askReason = (title, text, run) => ask({title:title, text:text, action:'Send back', fields:[{name:'text', label:'What has to change?', value:'', long:true, max:2000}], run:values => run(values.text)});
  function returnSelected(){
    if(!selected || !editable) return;
    const id = selected;
    askReason('Needs correction', 'The annotation stays out of training until someone corrects and accepts it.', text => sendStatus(id, 'return', text));
  }
  async function reviewImage(path, body){ review = await post(imageUrl(path), body); reviewRequest++; paintReview(); }
  function comment(){
    const id = selected;
    ask({title:$('studiocomment').textContent, action:'Add comment', text:'Comments cannot be edited or deleted later.', fields:[{name:'text', label:'Comment', value:'', long:true, max:2000}],
      run: async values => { if(id && !(await save())) throw problem; await reviewImage('/comments', {text:values.text, annotation_id:id}); }});
  }
  async function leave(){
    if(!info) return true;
    if(drag || drawing.length){ drag = null; drawing = []; }
    if(!changes().length || await save()) return true;
    say('This image has changes that are not saved yet. ' + problem.message, true);
    return false;
  }

  // Editing ---------------------------------------------------------------------
  // step: [[id, shape or null], ...]
  function commit(items){
    history.add(items.map(([id, after]) => ({id:id, before:shapes.get(id) || null, after:after})));
    items.forEach(([id, after]) => { if(after) shapes.set(id, after); else shapes.delete(id); });
    if(!shapes.has(selected)) selected = null;
    edited();
  }
  function add(shape){
    if(!current){ say('Add a category first.', true); return; }
    // crypto.randomUUID needs HTTPS, and the station can be opened over plain HTTP.
    const bytes = crypto.getRandomValues(new Uint8Array(16)); bytes[6] = bytes[6] & 15 | 64; bytes[8] = bytes[8] & 63 | 128;
    const id = [...bytes].map(value => value.toString(16).padStart(2, '0')).join('').replace(/^(.{8})(.{4})(.{4})(.{4})/, '$1-$2-$3-$4-');
    hiddenClasses.delete(current);
    selected = id; vertex = -1;
    commit([[id, {class_name:current, polygon:null, mask:false, ...shape}]]);
  }
  function travel(direction){
    if(!editable) return;
    drag = null; drawing = [];
    const ids = history[direction](shapes);
    if(!ids) return;
    selected = ids.find(id => shapes.has(id)) || null; vertex = -1;
    ids.forEach(id => hidden.delete(id));
    edited();
  }
  function remove(){
    if(!selected || !editable) return;
    const shape = shapes.get(selected);
    if(vertex >= 0 && shape.polygon){
      if(shape.polygon.length <= 3){ say('A polygon needs at least three points.', true); return; }
      const at = vertex; vertex = -1;
      reshape(shape.polygon.filter((_point, index) => index !== at));
    }else commit([[selected, null]]);
  }
  function reshape(points){
    if(S.area(points) * W() * H() < 1){ say('That would leave a polygon without an area.', true); paint(); return; }
    commit([[selected, S.withPolygon(shapes.get(selected), points)]]);
  }
  function choose(name){
    current = name;
    // With a drawing tool the choice is for the next annotation, not the one just drawn.
    if(tool === 'select' && selected && editable && shapes.get(selected).class_name !== name) commit([[selected, {...shapes.get(selected), class_name:name}]]);
    else paint();
  }
  function nudge(dx, dy){
    const shape = selected && shapes.get(selected);
    if(!shape || !editable || shape.mask) return;
    const moved = S.move(shape, dx / W(), dy / H());
    if(!S.sameShape(moved, shape)) commit([[selected, moved]]);
  }
  function finishPolygon(){
    const points = drawing; drawing = [];
    if(points.length < 3 || S.area(points) * W() * H() < 4){ if(points.length) say('A polygon needs at least three points that are not in a line.', true); draw(); return; }
    add({polygon:points, box:S.polygonBox(points)});
  }
  async function outline(){
    const id = selected;
    if(!id || !(await save())) return;
    try{
      const found = await call('/annotation/annotations/' + encodeURIComponent(id) + '/outline');
      if(selected !== id) return;
      commit([[id, S.withPolygon(shapes.get(id), found.polygon)]]);
      if(found.lost > 0.01) say('This mask has more than one part. Only the largest became a polygon. Undo brings the full mask back.');
    }catch(error){ fail(error); }
  }

  // Assistance --------------------------------------------------------------------
  async function loadHelper(){
    try{ helper = (await call('/annotation/assist')).assistants[0] || null; }
    catch(error){ helper = {label:'Assistance', available:false, error:error.message}; }
    paint();
  }
  function clearPrompts(){ prompts = {positive_points:[], negative_points:[], box:null, target:null, options:[], option:0, running:false, again:false, error:''}; }
  const prompted = () => prompts.positive_points.length || prompts.negative_points.length || prompts.box;
  function addPrompt(point, exclude){
    if(point.x < 0 || point.y < 0 || point.x > W() || point.y > H()) return;
    (exclude ? prompts.negative_points : prompts.positive_points).push(point);
    predict();
  }
  // One request at a time. Points added meanwhile go into the next one.
  async function predict(){
    const mine = prompts;
    if(mine.running){ mine.again = true; draw(); return; }
    mine.running = true; mine.error = ''; paint();
    do{
      mine.again = false;
      try{
        mine.options = (await post(imageUrl('/assist/' + helper.id + '/predict'),
          {positive_points:mine.positive_points, negative_points:mine.negative_points, box:mine.box})).candidates;
        mine.option = 0;
      }catch(error){ mine.options = []; mine.error = error.message; }
    }while(mine.again && mine === prompts);
    mine.running = false;
    if(mine === prompts) paint();
  }
  async function keep(){
    const mine = prompts, option = mine.options[mine.option];
    if(!option || mine.running) return;
    if(!current){ say('Add a category first.', true); return; }
    if(!(await save()) || mine !== prompts) return;
    mine.running = true;
    const before = mine.target ? shapes.get(mine.target) : null, sent = new Map(shapes);
    try{
      const body = {candidate_id:option.candidate_id, class_name:current};
      if(mine.target) Object.assign(body, {annotation_id:mine.target, revision:saved.get(mine.target).revision});
      const answer = await post(imageUrl('/assist/' + helper.id + '/keep'), body);
      saved = S.merge(saved, shapes, sent, answer.annotations);
      history.add([{id:answer.annotation_id, before:before, after:shapes.get(answer.annotation_id)}]);
      selected = answer.annotation_id; vertex = -1;
      clearPrompts();
    }catch(error){ mine.running = false; mine.error = error.message; }
    paint();
  }
  function improve(){
    let old = {};
    try{ old = JSON.parse(rowOf(selected).prompt_json) || {}; }catch(error){ /* Start without points. */ }
    clearPrompts();
    Object.assign(prompts, {positive_points:old.positive_points || [], negative_points:old.negative_points || [], box:old.box || null, target:selected});
    setTool('include');
    if(prompted()) predict();
  }
  const discard = () => { clearPrompts(); paint(); };

  // Drawing -------------------------------------------------------------------------
  const toScreen = (x, y) => [x * W() * view.scale + view.x, y * H() * view.scale + view.y];
  let queued = false;
  function draw(){ if(!queued){ queued = true; requestAnimationFrame(() => { queued = false; render(); }); } }
  function fit(){ const rect = canvas.getBoundingClientRect(); if(rect.width && info){ view = S.fit(rect.width, rect.height, W(), H()); fitted = true; } draw(); }
  function zoom(factor, x, y){
    const rect = canvas.getBoundingClientRect();
    view = S.zoomAt(view, factor, x == null ? rect.width / 2 : x, y == null ? rect.height / 2 : y); fitted = false; draw();
  }
  function path(ctx, points, open){
    ctx.beginPath();
    points.forEach(([x, y], index) => { const at = toScreen(x, y); if(index) ctx.lineTo(...at); else ctx.moveTo(...at); });
    if(!open) ctx.closePath();
  }
  const boxPoints = box => { const c = S.corners(box, 1, 1); return [[c.left,c.top],[c.right,c.top],[c.right,c.bottom],[c.left,c.bottom]]; };
  function dot(ctx, x, y, size, fill, stroke){
    const [sx, sy] = toScreen(x, y);
    ctx.beginPath(); ctx.arc(sx, sy, size, 0, Math.PI * 2);
    ctx.fillStyle = fill; ctx.fill(); ctx.strokeStyle = stroke; ctx.lineWidth = 1.5; ctx.stroke();
  }
  // Every line has a dark edge, so it shows on both light and dark parts of a photo.
  function line(ctx, colour, width, dash){
    ctx.setLineDash(dash || []);
    ctx.strokeStyle = 'rgba(15,27,45,.55)'; ctx.lineWidth = width + 2; ctx.stroke();
    ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.stroke(); ctx.setLineDash([]);
  }
  function render(){
    if($('view-studio').hidden) return;
    const ctx = canvas.getContext('2d'), rect = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.round(rect.width * dpr)), height = Math.max(1, Math.round(rect.height * dpr));
    if(canvas.width !== width || canvas.height !== height){ canvas.width = width; canvas.height = height; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#0f1b2d'; ctx.fillRect(0, 0, rect.width, rect.height);
    if(!info || !picture) return;
    ctx.imageSmoothingEnabled = view.scale < 3;
    ctx.drawImage(picture, view.x, view.y, W() * view.scale, H() * view.scale);
    shapes.forEach((shape, id) => { if(id !== selected && visible(id)) drawShape(ctx, id, shape); });
    if(selected && shapes.has(selected) && visible(selected)) drawShape(ctx, selected, drag && drag.shape || shapes.get(selected));
    drawPrompts(ctx);
    if(drag && drag.mode === 'new'){ path(ctx, boxPoints(S.boxFrom(drag.from.x, drag.from.y, drag.to.x, drag.to.y, W(), H()))); line(ctx, drag.area ? '#ffffff' : colourOf(current), 2, drag.area ? [6,4] : null); }
    if(drawing.length){
      path(ctx, pointer ? [...drawing, [S.clamp(pointer.x / W(), 0, 1), S.clamp(pointer.y / H(), 0, 1)]] : drawing, true); line(ctx, colourOf(current), 2);
      drawing.forEach(([x, y], index) => dot(ctx, x, y, index ? 4 : 6, '#fff', colourOf(current)));
    }
  }
  function drawShape(ctx, id, shape){
    if(prompts.target === id && prompts.options.length) return;  // Its replacement is shown instead.
    const colour = colourOf(shape.class_name), chosen = id === selected, status = statusOf(id);
    ctx.globalAlpha = status === 'rejected' && !chosen ? .45 : 1;
    if(shape.mask) drawMask(ctx, id, colour);
    path(ctx, shape.polygon || boxPoints(shape.box));
    if(shape.polygon || chosen){ ctx.fillStyle = colour + (chosen ? '40' : '2e'); ctx.fill(); }
    line(ctx, colour, chosen ? 3 : 2, status === 'rejected' ? [3,4] : status === 'accepted' ? null : [8,4]);
    if($('studionames').checked || chosen){
      const c = S.corners(shape.box, 1, 1), [x, y] = toScreen(c.left, c.top);
      ctx.font = '600 12px "IBM Plex Sans", system-ui, sans-serif';
      const wide = ctx.measureText(shape.class_name).width + 20, top = y > 20 ? y - 19 : y + 2;
      ctx.fillStyle = 'rgba(15,27,45,.82)'; ctx.fillRect(x, top, wide, 17);
      ctx.fillStyle = colour; ctx.fillRect(x, top, 5, 17);
      ctx.fillStyle = '#fff'; ctx.fillText(shape.class_name, x + 11, top + 13);
    }
    if(chosen && editable && !shape.mask){
      if(shape.polygon) shape.polygon.forEach(([x, y], index) => dot(ctx, x, y, index === vertex ? 6 : 4, index === vertex ? colour : '#fff', index === vertex ? '#fff' : colour));
      else Object.values(HANDLES).forEach(([hx, hy]) => { const c = S.corners(shape.box, 1, 1); dot(ctx, c.left + (c.right - c.left) * hx, c.top + (c.bottom - c.top) * hy, 5, '#fff', colour); });
    }
    ctx.globalAlpha = 1;
  }
  function drawMask(ctx, id, colour){
    let entry = masks.get(id);
    if(!entry){
      entry = {}; masks.set(id, entry);
      const source = new Image();
      source.onload = () => { entry.source = source; draw(); };
      source.src = '/annotation/annotations/' + encodeURIComponent(id) + '/mask';
    }
    if(!entry.source) return;
    if(entry.colour !== colour){
      const tint = document.createElement('canvas'); tint.width = entry.source.naturalWidth; tint.height = entry.source.naturalHeight;
      const paint = tint.getContext('2d'); paint.drawImage(entry.source, 0, 0);
      // The mask file is black and white without transparency. Black becomes transparent here.
      const data = paint.getImageData(0, 0, tint.width, tint.height), [r, g, b] = [1,3,5].map(at => parseInt(colour.slice(at, at + 2), 16));
      const bytes = data.data;
      for(let i = 0; i < bytes.length; i += 4){ bytes[i + 3] = bytes[i] ? 90 : 0; bytes[i] = r; bytes[i + 1] = g; bytes[i + 2] = b; }
      paint.putImageData(data, 0, 0); Object.assign(entry, {colour:colour, tint:tint});
    }
    ctx.drawImage(entry.tint, view.x, view.y, W() * view.scale, H() * view.scale);
  }
  function drawPrompts(ctx){
    const option = prompts.options[prompts.option];
    if(option){
      path(ctx, option.polygon.map(([x, y]) => [x / W(), y / H()]));
      ctx.fillStyle = 'rgba(255,255,255,.35)'; ctx.fill(); line(ctx, '#ffffff', 2);
    }
    if(prompts.box){ const b = prompts.box; path(ctx, boxPoints(S.boxFrom(b.x1, b.y1, b.x2, b.y2, W(), H()))); line(ctx, '#ffffff', 2, [6,4]); }
    // Plus and minus tell the two kinds apart without relying on colour.
    [[prompts.positive_points, '#15803d', true], [prompts.negative_points, '#b91c1c', false]].forEach(([points, colour, plus]) => points.forEach(point => {
      dot(ctx, point.x / W(), point.y / H(), 8, colour, '#fff');
      const [x, y] = toScreen(point.x / W(), point.y / H());
      ctx.fillStyle = '#fff'; ctx.fillRect(x - 4, y - 1, 8, 2); if(plus) ctx.fillRect(x - 1, y - 4, 2, 8);
    }));
  }

  // Pointer ---------------------------------------------------------------------------
  function at(event){ const rect = canvas.getBoundingClientRect(); return S.toImage(view, event.clientX - rect.left, event.clientY - rect.top); }
  // What is under the pointer on the selected annotation: {vertex}, {edge}, or {handle}.
  function grip(point){
    const shape = selected && shapes.get(selected);
    if(!shape || !editable || shape.mask || !visible(selected)) return null;
    const near = 9 / view.scale, x = point.x / W(), y = point.y / H();
    if(shape.polygon){
      let best = -1, least = near;
      shape.polygon.forEach(([px, py], index) => { const distance = Math.hypot((px - x) * W(), (py - y) * H()); if(distance <= least){ best = index; least = distance; } });
      if(best >= 0) return {vertex:best};
      const edge = S.nearestEdge(shape.polygon, x, y, W(), H());
      return edge.distance <= 5 / view.scale ? {edge:edge} : null;
    }
    const c = S.corners(shape.box, W(), H());
    const names = Object.keys(HANDLES).map(name => [name, Math.hypot(c.left + (c.right - c.left) * HANDLES[name][0] - point.x, c.top + (c.bottom - c.top) * HANDLES[name][1] - point.y)]);
    const [name, distance] = names.sort((a, b) => a[1] - b[1])[0];
    return distance <= near ? {handle:name} : null;
  }
  // The smallest annotation under the pointer, so one inside another can be reached.
  function hit(point){
    let best = null, least = Infinity;
    shapes.forEach((shape, id) => {
      if(!visible(id) || !S.inBox(shape.box, point, W(), H(), 4 / view.scale)) return;
      if(shape.polygon && !S.inPolygon(shape.polygon, point.x / W(), point.y / H()) && S.nearestEdge(shape.polygon, point.x / W(), point.y / H(), W(), H()).distance > 5 / view.scale) return;
      const size = shape.polygon ? S.area(shape.polygon) : shape.box.bbox_width * shape.box.bbox_height;
      if(size < least){ best = id; least = size; }
    });
    return best;
  }
  function down(event){
    if(!info || !picture || drag) return;
    canvas.focus({preventScroll:true});
    const point = at(event);
    if(event.button === 1 || space || tool === 'pan') drag = {mode:'pan', x:event.clientX, y:event.clientY, view:view};
    else if(event.button === 2){ if(tool === 'include') addPrompt(point, true); return; }
    else if(event.button) return;
    else if(tool === 'include' || tool === 'exclude'){ addPrompt(point, tool === 'exclude'); return; }
    else if(tool === 'polygon'){ addPoint(point); return; }
    else if(tool === 'box' || tool === 'area') drag = {mode:'new', area:tool === 'area', from:inside(point), to:inside(point)};
    else{
      const found = grip(point);
      if(found){
        let shape = shapes.get(selected), index = found.vertex;
        if(found.edge){
          const points = shape.polygon.slice(); index = found.edge.index + 1; points.splice(index, 0, [found.edge.x, found.edge.y]);
          shape = {...shape, polygon:points};
        }
        vertex = found.handle ? -1 : index;
        drag = found.handle ? {mode:'resize', handle:found.handle, start:shape} : {mode:'vertex', index:index, start:shape, shape:found.edge ? shape : null};
      }else{
        selected = hit(point); vertex = -1;
        if(selected && editable && !shapes.get(selected).mask) drag = {mode:'move', from:point, start:shapes.get(selected)};
        else if(!selected) drag = {mode:'pan', x:event.clientX, y:event.clientY, view:view};
        paint();
      }
    }
    if(drag){ drag.id = event.pointerId; drag.cx = event.clientX; drag.cy = event.clientY; canvas.setPointerCapture(event.pointerId); }
    draw();
  }
  const inside = point => ({x:S.clamp(point.x, 0, W()), y:S.clamp(point.y, 0, H())});
  function addPoint(point){
    const p = inside(point), last = drawing[drawing.length - 1], first = drawing[0];
    const close = other => other && Math.hypot(other[0] * W() - p.x, other[1] * H() - p.y) * view.scale;
    if(drawing.length > 2 && close(first) <= 9){ finishPolygon(); return; }
    if(last && close(last) < 3) return;  // The second half of a double-click.
    drawing.push([p.x / W(), p.y / H()]); draw();
  }
  function move(event){
    if(!info || !picture) return;
    pointer = at(event);
    if(!drag){ if(drawing.length) draw(); cursor(); return; }
    if(event.pointerId !== drag.id) return;
    // A click with a slightly unsteady hand must not move an annotation.
    if(!drag.moving && ['move','vertex','resize'].includes(drag.mode) && Math.hypot(event.clientX - drag.cx, event.clientY - drag.cy) < 3) return;
    drag.moving = true;
    if(drag.mode === 'pan'){ view = {scale:drag.view.scale, x:drag.view.x + event.clientX - drag.x, y:drag.view.y + event.clientY - drag.y}; fitted = false; }
    else if(drag.mode === 'new') drag.to = inside(pointer);
    else if(drag.mode === 'move') drag.shape = S.move(drag.start, (pointer.x - drag.from.x) / W(), (pointer.y - drag.from.y) / H());
    else if(drag.mode === 'resize') drag.shape = S.resize(drag.start, drag.handle, pointer.x / W(), pointer.y / H(), 1 / W(), 1 / H());
    else if(drag.mode === 'vertex'){ const p = inside(pointer); drag.shape = S.withPolygon(drag.start, drag.start.polygon.map((old, index) => index === drag.index ? [p.x / W(), p.y / H()] : old)); }
    draw();
  }
  function up(event){
    if(!drag || event.pointerId !== drag.id) return;
    const done = drag; drag = null;
    if(done.mode === 'new'){
      const {from, to} = done, wide = Math.abs(to.x - from.x), high = Math.abs(to.y - from.y);
      if(wide < 4 || high < 4){ if(!done.area){ selected = hit(from); vertex = -1; } paint(); return; }
      if(done.area){ prompts.box = {x1:Math.min(from.x, to.x), y1:Math.min(from.y, to.y), x2:Math.max(from.x, to.x), y2:Math.max(from.y, to.y)}; predict(); }
      else add({box:S.boxFrom(from.x, from.y, to.x, to.y, W(), H())});
    }else if(done.shape && done.moving && !S.sameShape(done.shape, shapes.get(selected))){
      if(done.shape.polygon) reshape(done.shape.polygon); else commit([[selected, done.shape]]);
    }else{ if(done.mode === 'vertex' && !done.moving && done.shape) vertex = -1; draw(); }
  }
  function cursor(){
    let name = 'default';
    if(space || tool === 'pan') name = 'grab';
    else if(tool !== 'select') name = 'crosshair';
    else if(pointer){
      const found = grip(pointer);
      name = !found ? (hit(pointer) ? 'move' : 'default') : found.handle ? CURSORS[found.handle] : found.edge ? 'copy' : 'pointer';
    }
    canvas.style.cursor = name;
  }

  // Panels ------------------------------------------------------------------------------
  function setTool(name){
    if(!editable && !['select','pan'].includes(name)) return;
    if(ASSIST_TOOLS.includes(name) && !(helper && helper.available)) return;
    drawing = []; drag = null; tool = name;
    if(!ASSIST_TOOLS.includes(name) && prompted()) clearPrompts();
    paint();
  }
  function paint(){ if(info){ paintBar(); paintTools(); paintClasses(); paintList(); paintSelected(); paintAssist(); paintReview(); } cursor(); draw(); }
  function paintBar(busy){
    const waiting = changes().length;
    $('studioname').textContent = info.image.filename; $('studioname').title = info.image.filename;
    $('studioback').textContent = info.dataset.name; $('studioback').href = '#dataset/' + info.dataset.dataset_id;
    $('studioposition').textContent = (info.position ? count(info.position) + ' of ' : 'Not in this list, ') + count(info.total);
    $('studioprevious').disabled = !info.previous; $('studionext').disabled = !info.next;
    $('studiosaved').textContent = !editable ? 'View only' : problem ? 'Not saved' : busy || waiting ? 'Saving' : 'Saved';
    $('studiosaved').className = 'badge' + (problem ? ' failed' : editable && !waiting && !busy ? ' completed' : '');
    $('studioproblem').hidden = !problem; $('studioproblemtext').textContent = problem ? problem.message : '';
    $('studioretry').hidden = !problem || problem.status === 409;
    $('studioundo').disabled = !editable || !history.past.length; $('studioredo').disabled = !editable || !history.future.length;
  }
  function paintTools(){
    document.querySelectorAll('#studiotools [data-tool]').forEach(item => {
      const name = item.dataset.tool, assisted = ASSIST_TOOLS.includes(name);
      item.setAttribute('aria-pressed', name === tool);
      item.disabled = assisted ? !(editable && helper && helper.available) : !editable && !['select','pan'].includes(name);
    });
    $('studiohint').textContent = HINTS[tool];
  }
  function paintClasses(){
    const totals = {};
    shapes.forEach(shape => { totals[shape.class_name] = (totals[shape.class_name] || 0) + 1; });
    $('studioclasses').replaceChildren(...classes.map((item, index) => {
      const name = item.class_name, off = hiddenClasses.has(name);
      const pickOne = button('', () => { choose(name); canvas.focus({preventScroll:true}); }, '', 'choice');
      pickOne.setAttribute('aria-pressed', name === current);
      pickOne.append(swatch(name), node('span', {className:'name'}, name), node('small', null, count(totals[name] || 0)), index < 9 ? node('kbd', {className:'keycap'}, index + 1) : '');
      return node('li', {className:off ? 'off' : ''}, pickOne,
        button(off ? 'Show' : 'Hide', () => { if(off) hiddenClasses.delete(name); else hiddenClasses.add(name); paint(); }, (off ? 'Show ' : 'Hide ') + name));
    }));
    $('studiorename').disabled = !current;
  }
  function swatch(name){ const mark = node('i', {className:'swatch'}); mark.style.background = colourOf(name); return mark; }
  function paintList(){
    $('studiocount').textContent = count(shapes.size);
    $('studioempty').hidden = !!shapes.size;
    const all = [...shapes.keys()], anyShown = all.some(id => !hidden.has(id));
    $('studiohideall').hidden = !shapes.size; $('studiohideall').textContent = anyShown ? 'Hide all' : 'Show all';
    $('studiohideall').onclick = () => { all.forEach(id => { if(anyShown) hidden.add(id); else hidden.delete(id); }); paint(); };
    $('studiolist').replaceChildren(...all.map(id => {
      const shape = shapes.get(id), off = !visible(id), kind = shape.polygon ? 'Polygon' : shape.mask ? 'Mask' : 'Box';
      const pickOne = button('', () => { selected = id; vertex = -1; setTool('select'); canvas.focus({preventScroll:true}); }, '', 'choice');
      pickOne.setAttribute('aria-pressed', id === selected);
      pickOne.append(swatch(shape.class_name), node('span', {className:'name'}, shape.class_name), node('small', null, kind + ', ' + STATUS[statusOf(id)].toLowerCase()));
      return node('li', {className:off ? 'off' : ''}, pickOne,
        button(hidden.has(id) ? 'Show' : 'Hide', () => { if(hidden.has(id)) hidden.delete(id); else hidden.add(id); paint(); }, (hidden.has(id) ? 'Show ' : 'Hide ') + shape.class_name));
    }));
  }
  function paintSelected(){
    const shape = selected && shapes.get(selected), row = selected && rowOf(selected), status = shape && statusOf(selected);
    $('studioselected').hidden = !shape;
    if(!shape) return;
    const box = shape.box;
    $('studiofacts').textContent = STATUS[status] + '. ' + Math.round(box.bbox_width * W()) + ' × ' + Math.round(box.bbox_height * H()) + ' px. '
      + (!row || row.source === 'manual' ? 'Drawn by hand.' : row.source === 'import' ? 'Imported.' : row.source === 'sam2-auto' ? 'Annotated by SAM2 from your samples.' : 'Made with ' + (helper && helper.source === row.source ? helper.label : row.source) + '.');
    $('studioactions').hidden = !editable;
    $('studioaccept').disabled = status === 'accepted'; $('studioreject').disabled = status === 'rejected';
    $('studioreturn').hidden = status === 'correction'; $('studioreopen').hidden = status !== 'correction';
    $('studiooutline').hidden = !shape.mask;
    $('studioimprove').hidden = !(row && helper && helper.available && row.source === helper.source);
  }
  function paintAssist(){
    $('studioassist').hidden = !editable || !helper;
    if(!helper) return;
    $('studioassistname').textContent = helper.label;
    const option = prompts.options[prompts.option];
    $('studioassisttext').textContent = !helper.available ? helper.error : prompts.error ? prompts.error
      : prompts.running && !option ? 'Finding the outline. The first one takes longer.'
      : option ? (prompts.target ? 'Keep this to replace the selected mask.' : 'Keep this as ' + current + ', or add points to improve it.')
      : 'Choose Include and click on an object. Its outline is saved only when you keep it.';
    $('studioassisttext').className = prompts.error || !helper.available ? 'error-text' : 'muted';
    $('studioassistactions').hidden = !prompted() && !prompts.target;
    $('studiokeep').disabled = !option || prompts.running;
    $('studioother').hidden = prompts.options.length < 2;
    $('studioother').textContent = 'Other outline (' + (prompts.option + 1) + ' of ' + prompts.options.length + ')';
  }

  // Keys ----------------------------------------------------------------------------------
  const KEYS = {v:() => setTool('select'), b:() => setTool('box'), p:() => setTool('polygon'), h:() => setTool('pan'),
    i:() => setTool('include'), x:() => setTool('exclude'), o:() => setTool('area'), f:fit, '+':() => zoom(1.25), '=':() => zoom(1.25), '-':() => zoom(.8),
    a:() => step(info.previous), d:() => step(info.next), e:() => setStatus('accept'), r:() => setStatus('reject'), c:returnSelected, n:() => { $('studionames').click(); }, '?':() => $('studiokeys').showModal()};
  const ARROWS = {ArrowLeft:[-1,0], ArrowRight:[1,0], ArrowUp:[0,-1], ArrowDown:[0,1]};
  function key(event){
    if(!info || $('view-studio').hidden || document.querySelector('dialog[open]') || event.target.matches('input:not([type=checkbox]),select,textarea')) return;
    const letter = event.key.toLowerCase(), control = event.ctrlKey || event.metaKey;
    let run = null;
    if(control){ if(letter === 'z') run = () => travel(event.shiftKey ? 'redo' : 'undo'); else if(letter === 'y') run = () => travel('redo'); }
    else if(event.altKey) return;
    else if(event.key === ' ' && !event.target.matches('button,a')){ space = true; cursor(); event.preventDefault(); return; }
    else if(ARROWS[event.key] && selected) run = () => nudge(...ARROWS[event.key].map(value => value * (event.shiftKey ? 10 : 1)));
    else if(event.key === 'Enter' && !event.target.matches('button,a')) run = drawing.length ? finishPolygon : keep;
    else if(event.key === 'Escape') run = () => { if(drag){ drag = null; draw(); } else if(drawing.length){ drawing = []; draw(); } else if(prompted() || prompts.target) discard(); else { selected = null; vertex = -1; setTool('select'); } };
    else if(event.key === 'Backspace' && drawing.length) run = () => { drawing.pop(); draw(); };
    else if(event.key === 'Delete' || event.key === 'Backspace') run = remove;
    else if(/^[1-9]$/.test(letter)) run = () => { if(classes[letter - 1]) choose(classes[letter - 1].class_name); };
    else run = KEYS[letter] || null;
    if(run){ event.preventDefault(); if(!drag || event.key === 'Escape') run(); }
  }

  // Wiring ----------------------------------------------------------------------------------
  Platform.view('studio', {needsProject:true, show:show, leave:leave});
  canvas.addEventListener('pointerdown', down);
  canvas.addEventListener('pointermove', move);
  canvas.addEventListener('pointerup', up);
  canvas.addEventListener('pointercancel', () => { drag = null; draw(); });
  canvas.addEventListener('pointerleave', () => { pointer = null; draw(); });
  canvas.addEventListener('dblclick', () => { if(tool === 'polygon' && drawing.length) finishPolygon(); });
  canvas.addEventListener('contextmenu', event => event.preventDefault());
  canvas.addEventListener('wheel', event => {
    if(!info || !picture) return;
    event.preventDefault();
    const rect = canvas.getBoundingClientRect();
    zoom(Math.exp(-S.clamp(event.deltaY, -100, 100) * .0015), event.clientX - rect.left, event.clientY - rect.top);
  }, {passive:false});
  document.addEventListener('keydown', key);
  document.addEventListener('keyup', event => { if(event.key === ' '){ space = false; cursor(); } });
  window.addEventListener('blur', () => { space = false; });
  window.addEventListener('beforeunload', event => { if(changes().length){ save(); event.preventDefault(); event.returnValue = ''; } });
  document.addEventListener('visibilitychange', () => { if(document.hidden && changes().length) save(); });
  new ResizeObserver(() => { if(info && picture){ if(fitted) fit(); else render(); } }).observe(canvas);

  document.querySelectorAll('#studiotools [data-tool]').forEach(item => { item.onclick = () => { setTool(item.dataset.tool); canvas.focus({preventScroll:true}); }; });
  const bind = (id, action) => { $(id).onclick = () => { action(); canvas.focus({preventScroll:true}); }; };
  bind('studiozoomin', () => zoom(1.25)); bind('studiozoomout', () => zoom(.8)); bind('studiofit', fit);
  bind('studioundo', () => travel('undo')); bind('studioredo', () => travel('redo'));
  bind('studioprevious', () => step(info.previous)); bind('studionext', () => step(info.next));
  bind('studioaccept', () => setStatus('accept')); bind('studioreject', () => setStatus('reject'));
  bind('studioreopen', () => setStatus('reopen')); $('studioreturn').onclick = returnSelected;
  $('studiocomment').onclick = comment;
  $('studioimagereturn').onclick = () => askReason('Image needs correction', 'Use this when something is missing or the whole image is wrong.', text => reviewImage('/correction', {needed:true, text:text}));
  $('studioimagereopen').onclick = () => reviewImage('/correction', {needed:false}).catch(fail);
  bind('studiodelete', () => { vertex = -1; remove(); }); bind('studiooutline', outline); bind('studioimprove', improve);
  bind('studiokeep', keep); bind('studiodiscard', discard);
  bind('studioother', () => { prompts.option = (prompts.option + 1) % prompts.options.length; paint(); });
  bind('studioretry', save);
  $('studioreload').onclick = () => { shapes = new Map([...saved].map(([id, old]) => [id, old.shape])); problem = null; show(info.dataset.dataset_id, info.image.image_id).catch(fail); };
  $('studionames').onchange = draw;
  $('studiofilter').onchange = async () => { if(await leave()) openFirst(info.dataset.dataset_id).catch(fail); canvas.focus({preventScroll:true}); };
  $('studiohelp').onclick = () => $('studiokeys').showModal();
  $('studiokeysclose').onclick = () => $('studiokeys').close();
  const categories = () => '/annotation/datasets/' + encodeURIComponent(info.dataset.dataset_id) + '/categories';
  $('studioadd').onclick = () => ask({title:'Add category', action:'Add', fields:[{name:'name', label:'Name', value:''}], run: async values => {
    classes = (await post(categories(), values)).categories; current = values.name.trim(); paint();
  }});
  $('studiorename').onclick = () => ask({title:'Rename category', action:'Rename', fields:[{name:'name', label:'Name', value:current}],
    text:'All annotations in this category get the new name, on every image.', run: async values => {
      if(!(await save())) throw new Error('Save this image first. ' + problem.message);
      await send('PATCH', categories() + '/' + classes.find(item => item.class_name === current).class_id, values);
      current = values.name.trim();
      await show(info.dataset.dataset_id, info.image.image_id);
    }});
})();
