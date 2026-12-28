'use strict';
// Model Training: start a run, follow it, pause it, and download its best model.
(function(){
  const {$, say, call, post, node, row, button, number, count, when, ask} = Platform;
  const API = '/training/runs';
  const STATUS = {queued:'Waiting', running:'Training', completed:'Finished', failed:'Failed', cancelled:'Stopped', interrupted:'Interrupted', paused:'Paused'};
  const SCHEDULE = {constant:'Stays the same', linear:'Falls steadily to the end', cosine:'Falls along a curve to the end', step:'Falls once near the end'};
  const WAITING = {armed:'Waiting, because the camera line is armed', inspecting:'Waiting for an inspection'};
  const fail = error => say(error.message, true);
  const score = value => value == null ? '' : value.toFixed(3);
  const plural = (total, one, many) => count(total) + ' ' + (total === 1 ? one : many);
  let choices = null, timer = null, shown = null, drawn = '', rateTouched = false;

  function time(seconds){
    if(seconds < 90) return Math.max(1, Math.round(seconds)) + ' s';
    const minutes = Math.round(seconds / 60);
    return minutes < 90 ? minutes + ' min' : Math.floor(minutes / 60) + ' h ' + minutes % 60 + ' min';
  }
  const label = run => run.status !== 'running' ? STATUS[run.status] : run.request === 'pause' ? 'Pausing' : run.request === 'stop' ? 'Stopping' : STATUS.running;
  const badge = (item, run) => { item.className = 'badge ' + run.status; item.textContent = label(run); return item; };
  function doing(run){
    const state = run.progress || {}, done = 'Epoch ' + count(Math.min(run.epochs_done + (run.status === 'running' ? 1 : 0), run.epochs)) + ' of ' + count(run.epochs);
    if(run.status === 'queued') return 'Waiting for its turn';
    if(run.status !== 'running') return count(run.epochs_done) + ' of ' + count(run.epochs) + ' epochs';
    if(state.waiting) return done + '. ' + WAITING[state.waiting];
    return run.progress && state.phase !== 'starting' ? done + (state.phase === 'checking' ? ', checking accuracy' : '') : 'Preparing';
  }
  // Polls while something moves and the view is open.
  function again(view, work, active){
    clearTimeout(timer);
    if(active) timer = setTimeout(() => { if(!$(view).hidden) work().catch(fail); }, 1500);
  }

  // All trainings ------------------------------------------------------------
  const METHOD = {dfine:['Transformer detector. Finds small parts well.', 'This station can inspect with it.'],
    yolo11:['Fast detector, the newer YOLO here.', 'For testing and download. Station inspection cannot use it yet.'], yolov8:['Fast detector, widely supported.', 'For testing and download. Station inspection cannot use it yet.'],
    rtdetr:['Large transformer detector. Trains slower and needs more GPU memory.', 'For testing and download. Station inspection cannot use it yet.']};
  function methods(){
    const usable = family => choices.sizes.some(item => item.family === family && item.installed);
    $('trainmethods').replaceChildren(...choices.families.map(item => {
      const [text, use] = METHOD[item.family] || ['', ''], card = button('', () => { $('trainfamily').value = item.family; $('trainfamily').dispatchEvent(new Event('input')); }, '', 'method');
      card.append(node('b', null, item.name), node('span', null, text), node('small', {className:item.family === 'dfine' ? 'good' : ''}, usable(item.family) ? use : item.problem || 'The start weights are not installed.'));
      card.disabled = !usable(item.family); card.dataset.family = item.family;
      return card;
    }));
    paintMethod();
  }
  const paintMethod = () => $('trainmethods').querySelectorAll('button').forEach(item => item.setAttribute('aria-pressed', item.dataset.family === $('trainfamily').value));
  // A training needs a fixed copy of the accepted annotations. People should not have to know that.
  function preparation(datasetId){
    const known = Platform.flow.dataset, own = choices.versions.filter(item => known && item.dataset_id === known.dataset_id), s = Platform.flow.state('review');
    $('trainingprepare').hidden = !Platform.canEdit || !known;
    if($('trainingprepare').hidden) return;
    $('preparetext').textContent = !s.accepted ? 'Accept annotations of ' + known.name + ' in the review first.'
      : (own.length ? 'The newest training data of ' + known.name + ' is version ' + own[0].version_name + ' from ' + when(own[0].created_at) + ' with ' + count(own[0].annotations) + ' annotations. Prepare it again after you accept more photos.'
        : 'This makes a fixed copy of the accepted annotations of ' + known.name + ' for training, ' + plural(s.accepted, 'photo', 'photos') + '. Photos without a split are divided into 70% training, 20% validation, and 10% test.')
        + (s.to_review || s.corrections ? ' Some annotations are not accepted yet and stay out.' : '');
    $('prepare').disabled = !s.accepted;
    $('prepare').className = 'button' + (own.length ? ' quiet' : ''); $('prepare').textContent = own.length ? 'Prepare again' : 'Prepare training data';
    if(datasetId && own.length) $('trainversion').value = own[0].version_id;
  }
  const divide = (known, scope) => post('/annotation/datasets/' + known.dataset_id + '/splits', {confirm:true, seed:42, scope:scope, ratios:{train:.7, val:.2, test:.1}});
  // Photos that already have a split keep it, unless one of the three would be empty and the person agrees.
  async function prepare(){
    const known = Platform.flow.dataset, splitsOf = async () => (await call('/annotation/datasets/' + known.dataset_id + '/statistics')).statistics.splits;
    try{
      let splits = await splitsOf();
      if(splits.capture.images){ await divide(known, 'unassigned'); splits = await splitsOf(); }
      const empty = [['train','training'], ['valid','validation'], ['test','test']].filter(([name]) => !splits[name].images).map(([,label]) => label);
      if(!empty.length) return await publish(known);
      ask({title:'Divide the photos again?', action:'Divide and prepare', text:'There are no ' + empty.join(' and no ') + ' photos. A training needs all three groups. Every photo gets a new group: 70% training, 20% validation, and 10% test.',
        run: async () => { await divide(known, 'all'); await publish(known); }});
    }catch(error){ fail(error); }
  }
  async function publish(known){
    const names = choices.versions.filter(item => item.dataset_id === known.dataset_id).map(item => item.version_name);
    let number = names.length + 1;
    while(names.includes('v' + number)) number++;
    $('prepare').disabled = true; say('Preparing the training data. This can take a minute.');
    try{
      await post('/annotation/coco-master/publish', {confirm:true, dataset_id:known.dataset_id, version_name:'v' + number, split_mode:'preserve'});
      await show(known.dataset_id); say('The training data is ready as version v' + number + '. Choose a training method.');
    }catch(error){ fail(error); }
    finally{ $('prepare').disabled = false; }
  }
  async function show(datasetId){
    clearTimeout(timer);
    choices = await call(API + '/options');
    $('trainingproblem').hidden = !choices.problem; $('trainingproblem').textContent = choices.problem || '';
    $('trainingform').hidden = !Platform.canEdit || !!choices.problem || !choices.versions.length;
    const before = $('trainversion').value;
    $('trainversion').replaceChildren(...choices.versions.map(item => new Option(item.dataset + ', version ' + item.version_name, item.version_id)));
    if(choices.versions.some(item => item.version_id === before)) $('trainversion').value = before;
    if(!$('trainfamily').options.length){
      const usable = family => choices.sizes.some(item => item.family === family && item.installed);
      $('trainfamily').replaceChildren(...choices.families.map(item => Object.assign(new Option(item.name + (usable(item.family) ? '' : ' (not installed)'), item.family), {disabled:!usable(item.family)})));
      $('trainfamily').value = (choices.families.find(item => usable(item.family)) || {}).family || '';
      sizes();
      $('trainimage').replaceChildren(...choices.image_sizes.map(([width, height]) => new Option(width + ' × ' + height + (width === height ? '' : ' (whole camera photo)'), width)));
    }
    methods();
    preparation(datasetId);
    advise();
    await list();
  }
  function sizes(){
    const family = choices.families.find(item => item.family === $('trainfamily').value), own = choices.sizes.filter(item => item.family === $('trainfamily').value);
    $('trainsize').replaceChildren(...own.map(item => Object.assign(new Option(item.name + (item.installed ? '' : ' (start weights not installed)'), item.architecture), {disabled:!item.installed})));
    const installed = own.filter(item => item.installed).map(item => item.architecture);
    $('trainsize').value = installed.includes('dfine_s') ? 'dfine_s' : installed[0] || '';
    $('trainschedule').replaceChildren(...(family ? family.schedulers : []).map(name => new Option(SCHEDULE[name], name)));
    rateTouched = false;
  }
  function advise(){
    const version = choices.versions.find(item => item.version_id === $('trainversion').value), notes = [];
    if(!rateTouched) $('trainrate').value = (choices.sizes.find(item => item.architecture === $('trainsize').value) || {}).learning_rate || (version || {}).yolo_rate || '';
    if(!version) return;
    const train = version.splits.train || 0, val = version.splits.val || 0, size = Number($('trainimage').value), [width, height] = choices.image_sizes.find(shape => shape[0] === size), whole = width !== height, pixels = Math.round((version.object_share || 0) * Math.sqrt(width * height));
    $('trainfacts').textContent = images(train) + ' for training, ' + images(val) + ' for validation, ' + plural(version.annotations, 'annotation', 'annotations') + '. Categories: ' + version.categories.join(', ') + '.';
    if(!train || !val) notes.push(['This version needs training and validation images. Apply a split to the dataset and create a new version.', true]);
    else if(train < Number($('trainbatch').value)) notes.push(['The batch size is larger than the number of training images.', true]);
    if(val && val < 30) notes.push(['With only ' + images(val) + ' for validation, small differences in accuracy are chance.']);
    if(pixels) notes.push(['A typical object is about ' + pixels + ' pixels wide at this image size.' + (pixels < 16 ? ' That is very small. A larger image size can find more of them.' : ''), pixels < 16]);
    if(whole) notes.push(['Whole camera photos keep every detail, but need far more GPU memory and time. On a 12 GB GPU the YOLO Nano models fit with batch size 1 or 2, and learn best at this size. D-FINE Small fits with batch size 1, but learns slowly. Larger models do not fit.', true]);
    else if(size > 640) notes.push(['A larger image size needs more GPU memory. Use a smaller batch size if training fails.']);
    $('trainnotes').replaceChildren(...notes.map(([text, warning]) => node('li', {className:warning ? 'warning-text' : ''}, text)));
    $('trainstart').disabled = !train || !val;
  }
  const images = total => plural(total, 'image', 'images');
  async function list(){
    const data = await call(API);
    if($('view-training').hidden) return;
    const running = data.runs.some(run => run.status === 'running');
    $('trainingstation').hidden = !(running && data.station);
    $('trainingstation').textContent = data.station === 'armed' ? 'The camera line is armed. Training waits until it is disarmed.' : 'An inspection is running. Training goes on when it ends.';
    $('trainingother').hidden = !data.other;
    $('noruns').hidden = !!data.runs.length; $('runtable').hidden = !data.runs.length;
    $('runrows').replaceChildren(...data.runs.map(run => row([
      node('span', null, node('a', {href:'#run/' + run.job_id}, run.name), node('small', null, when(run.created_at) + ', ' + run.created_by)), run.model,
      run.dataset + (run.version ? ', version ' + run.version : ''), badge(node('span'), run), doing(run), [score(run.best_map), 'num'], [score(run.best_map50), 'num']])));
    again('view-training', list, data.other || data.runs.some(run => run.status === 'running' || run.status === 'queued'));
  }
  async function start(event){
    event.preventDefault();
    if($('trainstart').disabled) return;
    $('trainstart').disabled = true;
    say('Checking the dataset files.');
    const body = {confirm:true, version_id:$('trainversion').value, architecture:$('trainsize').value, image_size:Number($('trainimage').value), epochs:Number($('trainepochs').value),
      batch_size:Number($('trainbatch').value), scheduler:$('trainschedule').value, seed:Number($('trainseed').value)};
    if($('trainrate').value) body.learning_rate = Number($('trainrate').value);
    if($('trainpatience').value) body.patience = Number($('trainpatience').value);
    if($('trainname').value.trim()) body.name = $('trainname').value.trim();
    try{ const run = (await post(API, body)).run; say(''); $('trainname').value = ''; Platform.go('run/' + run.job_id); }
    catch(error){ fail(error); }
    finally{ $('trainstart').disabled = false; }
  }

  // One training -------------------------------------------------------------
  async function open(id){
    clearTimeout(timer);
    shown = id; drawn = '';
    $('runlogbox').open = false;
    await refresh();
  }
  async function refresh(){
    const id = shown, data = await call(API + '/' + id), run = data.run;
    if(id !== shown || $('view-run').hidden) return;
    $('runname').textContent = run.name;
    badge($('runstatus'), run);
    $('runabout').textContent = run.dataset + (run.version ? ', version ' + run.version : '') + '. Started by ' + run.created_by + ', ' + when(run.created_at) + '.';
    $('runerror').hidden = !run.error; $('runerror').textContent = run.error || '';
    $('runprogress').textContent = doing(run);
    $('runbar').max = run.epochs;
    const state = run.progress || {}, part = state.phase === 'training' && state.steps ? state.step / state.steps : 0;
    $('runbar').value = run.epochs_done + part;
    const left = run.status === 'running' && run.epochs_done ? run.seconds / run.epochs_done * (run.epochs - run.epochs_done) : 0;
    $('runtime').textContent = run.note || [run.seconds ? time(run.seconds) + ' so far' : '', left ? 'about ' + time(left) + ' left' : ''].filter(Boolean).join(', ');
    if(run.note || ['completed','cancelled','failed'].includes(run.status)) $('runtime').textContent = [run.note, run.seconds ? 'Took ' + time(run.seconds) : ''].filter(Boolean).join(' ');
    const latest = run.metrics[run.metrics.length - 1] || {};
    $('runnumbers').replaceChildren(number('Best mAP50-95', score(run.best_map) || 'None yet', run.best_epoch ? 'in epoch ' + run.best_epoch : ''),
      number('mAP50 of that epoch', score(run.best_map50) || 'None yet'), number('Latest mAP50-95', score(latest.map) || 'None yet', latest.epoch ? 'in epoch ' + latest.epoch : ''),
      number('Latest loss', latest.loss == null ? 'None yet' : latest.loss.toFixed(2)));
    actions(run);
    registration(run, data.model);
    charts(run);
    const set = run.settings;
    $('runsettings').replaceChildren(...[['Model', run.model], ['Image size', set.image_size + ' × ' + set.image_height], ['Epochs', set.epochs], ['Batch size', set.batch_size], ['Learning rate', set.learning_rate, SCHEDULE[set.scheduler]],
      ['Warm-up', plural(set.warmup_epochs, 'epoch', 'epochs')], ['Early stop', set.early_stopping.enabled ? set.early_stopping.patience + ' epochs' : 'Off'], ['Random seed', set.seed],
      ['Images', count(run.splits.train), count(run.splits.val) + ' validation'], ['Categories', count(run.categories.length), run.categories.join(', ')]].map(item => number(...item)));
    if($('runlogbox').open) await log();
    again('view-run', refresh, run.status === 'running' || run.status === 'queued');
  }
  function actions(run){
    const can = Platform.canEdit, list = [], act = name => async () => { await post(API + '/' + run.job_id + '/' + name, {confirm:true}); await refresh(); };
    const simple = name => async () => { try{ say(''); await act(name)(); } catch(error){ fail(error); } };
    if(can && run.status === 'running' && !run.request) list.push(button('Pause', simple('pause'), '', 'button quiet'));
    if(can && ['paused','interrupted'].includes(run.status)) list.push(button('Continue', simple('resume'), '', 'button'));
    if(can && ['queued','running','paused','interrupted'].includes(run.status) && run.request !== 'stop') list.push(button('Stop', () => ask({title:'Stop this training?', action:'Stop training', danger:true,
      text:'It cannot continue later. The best model so far is kept. To continue later, use Pause.', run:act('stop')}), '', 'button quiet'));
    // Keep the buttons while nothing changes, so that focus and clicks are not lost.
    const key = run.status + run.request;
    if($('runactions').dataset.key !== key || !$('runactions').children.length){ $('runactions').dataset.key = key; $('runactions').replaceChildren(...list); }
    $('runmodel').hidden = !can || !run.has_model;
    $('runmodel').href = API + '/' + run.job_id + '/model';
  }
  // The best model can still change until the training has ended.
  function registration(run, model){
    $('runregister').hidden = !Platform.canEdit || !!model || !run.has_model || !['completed','cancelled','failed'].includes(run.status);
    $('runregistered').hidden = !model;
    if(model) $('runregistered').href = '#model/' + model.model_id;
    $('runregister').onclick = () => ask({title:'Add this model to the registry?', action:'Add model', text:'The best model is copied, so it stays when this training is gone. A name that exists gets a new version.',
      fields:[{name:'name', label:'Name', value:(run.dataset + ' ' + run.model).replace(/[\/\\]/g, '-').slice(-80).trim()}],
      run: async values => { const made = await post('/training/models/from-run', {confirm:true, job_id:run.job_id, name:values.name}); Platform.go('model/' + made.model.model_id); }});
  }
  function charts(run){
    const key = run.job_id + JSON.stringify(run.metrics[run.metrics.length - 1] || null) + run.metrics.length;
    $('runcharts').hidden = !run.metrics.length;
    if(key === drawn) return;
    drawn = key;
    const rows = run.metrics.map(item => ({x:item.epoch, ...item}));
    $('runaccuracynote').textContent = 'mAP50 counts a box as found when it roughly fits. mAP50-95 also asks for an exact fit. 1 is perfect.'
      + (run.splits.val < 30 ? ' There are only ' + images(run.splits.val || 0) + ', so small differences are chance.' : '');
    Platform.lines($('accuracychart'), {rows, xName:'Epoch', max:1, format:(value, axis) => value.toFixed(axis ? 1 : 3), label:'Accuracy by epoch',
      series:[{key:'map', name:'mAP50-95'}, {key:'map50', name:'mAP50'}]});
    const validated = rows.some(item => item.val_loss != null), loss = value => [value == null ? '' : value.toFixed(2), 'num'];
    Platform.lines($('losschart'), {rows, xName:'Epoch', format:(value, axis) => axis ? String(Number(value.toPrecision(3))) : value.toFixed(2), label:'Loss by epoch',
      series:[{key:'loss', name:'Training'}, ...(validated ? [{key:'val_loss', name:'Validation'}] : [])]});
    $('runlossnote').textContent = 'Lower is better. It should fall and then level off.' + (validated ? ' If the validation loss rises while the training loss falls, the model learns the training photos by heart.' : ' D-FINE does not measure a loss on validation images.');
    $('epochrows').replaceChildren(...rows.slice().reverse().map(item => row([[item.epoch, 'num'], [score(item.map), 'num'], [score(item.map50), 'num'], loss(item.loss), loss(item.val_loss)])));
  }
  async function log(){
    const text = (await call(API + '/' + shown + '/log')).log, box = $('runlog'), end = box.scrollTop + box.clientHeight >= box.scrollHeight - 20;
    box.textContent = text || 'The log is empty.';
    if(end) box.scrollTop = box.scrollHeight;
  }

  Platform.view('training', {needsProject:true, ofDataset:true, show:show});
  Platform.view('run', {needsProject:true, under:'training', show:open});
  $('trainingform').onsubmit = start;
  let usualBatch = '';  // Whole camera photos start with one at a time. The other sizes get their number back.
  $('trainimage').addEventListener('input', () => {
    const [width, height] = choices.image_sizes.find(shape => shape[0] === Number($('trainimage').value));
    if(width !== height){ usualBatch = $('trainbatch').value; $('trainbatch').value = 1; }
    else if(usualBatch){ $('trainbatch').value = usualBatch; usualBatch = ''; }
  });
  ['trainversion','trainsize','trainimage','trainbatch'].forEach(id => { $(id).addEventListener('input', advise); });
  $('trainfamily').addEventListener('input', () => { sizes(); paintMethod(); advise(); });
  $('prepare').onclick = prepare;
  $('trainrate').addEventListener('input', () => { rateTouched = !!$('trainrate').value; });
  $('runlogbox').addEventListener('toggle', () => { if($('runlogbox').open) log().catch(fail); });
  window.addEventListener('resize', () => { if(!$('view-run').hidden && shown){ drawn = ''; refresh().catch(fail); } });
})();
