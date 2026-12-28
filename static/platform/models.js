'use strict';
// Model Registry: registered models, which one is active, how they compare, and starting an evaluation.
(function(){
  const {$, say, call, post, node, row, button, number, count, when, percent, ask} = Platform;
  const API = '/training/models', EVALUATIONS = '/training/evaluations', PAGE = 60, MOST = 60;
  const SPLIT = {train:'training', val:'validation', test:'test'};
  const STATUS = {queued:'Waiting', running:'Running', completed:'Finished', failed:'Failed', cancelled:'Stopped'};
  const fail = error => say(error.message, true);
  const score = value => value == null ? '' : value.toFixed(3);
  const share = value => value == null ? '' : percent(value, 1);
  const plural = (total, one, many) => count(total) + ' ' + (total === 1 ? one : many);
  const title = item => item.model_name + ', version ' + item.model_version;
  const photosOf = item => item.kind === 'try' ? plural(item.images, 'chosen image', 'chosen images') + ' of ' + item.dataset
    : item.dataset + ', version ' + item.version + ', ' + plural(item.images, SPLIT[item.split] + ' photo', SPLIT[item.split] + ' photos');
  const badge = item => node('span', {className:'badge ' + item.status}, item.request === 'stop' && item.status === 'running' ? 'Stopping' : STATUS[item.status]);
  Platform.evaluations = {SPLIT, STATUS, score, share, plural, title, photosOf, badge};
  let timer = null, all = null, model = null, versions = [], chosen = new Set(), offset = 0, images = [];

  function again(view, work, active){
    clearTimeout(timer);
    if(active) timer = setTimeout(() => { if(!$(view).hidden) work().catch(fail); }, 1500);
  }
  const moving = list => list.some(item => item.status === 'queued' || item.status === 'running');

  // All models ---------------------------------------------------------------
  async function show(){
    clearTimeout(timer);
    all = await call(API + '/overview');
    if($('view-models').hidden) return;
    const active = all.models.find(item => item.active);
    $('nomodels').hidden = !!all.models.length; $('modeltable').hidden = !all.models.length;
    $('modelstation').hidden = !(Platform.canEdit && all.station_model);
    $('modelrows').replaceChildren(...all.models.map(item => {
      const best = all.evaluations.find(entry => entry.model_id === item.model_id && entry.kind === 'measure' && entry.status === 'completed');
      return row([node('a', {href:'#model/' + item.model_id}, title(item)), item.model, status(item), [best ? score(best.map50) : '', 'num'],
        best ? photosOf(best) : 'Not evaluated', when(item.registered_at)]);
    }));
    $('activename').replaceChildren(active ? node('a', {href:'#model/' + active.model_id}, title(active)) : 'None');
    $('activeuse').textContent = !active ? 'D-FINE inspection uses the station\'s own model.' : !active.inspection.usable ? 'Inspection cannot use this model and keeps the station\'s own one. ' + active.inspection.reason
      : active.inspection.refused ? 'D-FINE inspection uses this model, but it should not. ' + active.inspection.refused + ' Go back or deactivate it.'
      : active.weights_present ? 'D-FINE inspection uses this model wherever this project is open.' + Platform.expected.warning(all.expected) : 'The weights of this model are missing, so D-FINE inspection stops with an error while this project is open. Go back or deactivate it.';
    $('activeactions').replaceChildren(...(Platform.canEdit ? [active && button('Deactivate', deactivate, '', 'button quiet'),
      all.earlier && !all.earlier.inspection.refused && button('Go back to ' + title(all.earlier), rollBack, '', 'button quiet')].filter(Boolean) : []));
    Platform.expected.paint(all.expected);
    await comparison();
    again('view-models', show, moving(all.evaluations));
  }
  function status(item){
    if(item.active) return node('span', {className:'badge completed'}, 'Active');
    if(!item.weights_present) return node('span', {className:'badge failed'}, item.artifact ? 'Weights missing' : 'Description only');
    return node('span', {className:'badge'}, 'Registered');
  }
  const reason = [{name:'reason', label:'Reason', max:240, value:''}];
  const effect = (item, expected) => item.inspection.usable ? ' From the next photo, D-FINE inspection uses it wherever this project is open.' + Platform.expected.warning(expected)
    : ' Inspection cannot use it and keeps the station\'s own model. ' + item.inspection.reason;
  const deactivate = () => ask({title:'Deactivate this model?', action:'Deactivate', text:'D-FINE inspection then uses the station\'s own model again.', fields:reason,
    run: async values => { await post(API + '/deactivate', {confirm:true, ...values}); await refresh(); }});
  const rollBack = () => ask({title:'Go back to ' + title(all.earlier) + '?', action:'Go back', text:'It becomes the active model.' + effect(all.earlier, all.expected), fields:reason,
    run: async values => { await post(API + '/rollback', {confirm:true, model_id:all.earlier.model_id, ...values}); await refresh(); }});
  const refresh = () => $('view-model').hidden ? show() : showModel(model.model_id);

  // Only results on the same photos can be compared.
  async function comparison(){
    const groups = new Map();
    all.evaluations.filter(item => item.kind === 'measure' && item.status === 'completed').forEach(item => groups.set(item.version_id + '/' + item.split, photosOf(item)));
    $('comparecard').hidden = !groups.size;
    if(!groups.size) return;
    const before = $('comparephotos').value;
    $('comparephotos').replaceChildren(...[...groups].map(([key, name]) => new Option(name, key)));
    if(groups.has(before)) $('comparephotos').value = before;
    const [version, split] = $('comparephotos').value.split('/');
    const found = (await call(API + '/compare?' + new URLSearchParams({version_id:version, split:split}))).evaluations;
    const best = (key, low) => { const values = found.map(item => key(item)).filter(Number.isFinite); return found.length > 1 ? (low ? Math.min : Math.max)(...values) : null; };
    const COLUMNS = [[item => item.map, score], [item => item.map50, score], [item => item.summary.precision, share], [item => item.summary.recall, share],
      [item => item.summary.missed, count, true], [item => item.summary.wrong, count, true], [item => item.summary.extra, count, true], [item => item.milliseconds, value => value.toFixed(0) + ' ms', true]];
    const tops = COLUMNS.map(([key, , low]) => best(key, low));
    $('comparerows').replaceChildren(...found.map(item => row([node('span', null, node('a', {href:'#evaluation/' + item.evaluation_id}, title(item)),
      item.summary.seen_in_training ? node('small', {className:'warning-text'}, 'Trained with ' + count(item.summary.seen_in_training) + ' of these photos') : null,
      item.summary.seen_in_training === null ? node('small', null, 'Its training photos are not known') : null),
      ...COLUMNS.map(([key, format], index) => [node(key(item) === tops[index] ? 'b' : 'span', null, key(item) == null ? '' : format(key(item))), 'num'])])));
    $('comparenote').textContent = 'Found boxes count from a confidence of ' + percent(found[0].confidence, 1) + '. The best value of each column is bold.'
      + (found[0].images < 30 ? ' With only ' + plural(found[0].images, 'photo', 'photos') + ', small differences are chance.' : '');
  }

  // One model -----------------------------------------------------------------
  async function showModel(id){
    clearTimeout(timer);
    const data = await call(API + '/' + encodeURIComponent(id) + '/page');
    if($('view-model').hidden) return;
    const other = !model || model.model_id !== id;
    model = data.model;
    $('modelname').textContent = title(model);
    $('modelstatus').replaceChildren(status(model));
    const source = model.source || {};
    $('modelabout').textContent = 'Registered by ' + model.registered_by + ', ' + when(model.registered_at) + '.';
    $('modelfacts').replaceChildren(...[['Model', model.model], ['Image size', model.image_size + ' × ' + model.image_height], ['Categories', count(model.classes.length), model.classes.map(item => item.class_name).join(', ')],
      ['Trained on', model.trained_on ? model.trained_on.dataset : 'Not known', model.trained_on ? 'version ' + model.trained_on.version : ''], ['Trained', new Date(model.created_at).toLocaleDateString()],
      ...(source.map == null ? [] : [['Best mAP50-95 in training', score(source.map), 'in epoch ' + source.epoch]]),
      ['Licence', model.licence_status === 'approved' ? 'Approved' : 'Not confirmed', 'Check it before commercial use']].map(item => number(...item)));
    $('modelfile').textContent = model.artifact ? 'File in the project: ' + model.artifact : '';
    $('modeluse').textContent = !model.weights_present ? '' : model.inspection.refused ? 'This model must not inspect. ' + model.inspection.refused : model.inspection.usable ? 'D-FINE inspection can use this model.' : 'Inspection cannot use this model. ' + model.inspection.reason;
    $('modelrun').hidden = source.kind !== 'run'; $('modelrun').href = '#run/' + source.job_id;
    $('modelweights').hidden = !Platform.canEdit || !model.weights_present; $('modelweights').href = API + '/' + model.model_id + '/weights';
    $('modelactivate').hidden = !Platform.canEdit || model.active || !model.weights_present || !!model.inspection.refused;
    $('modeldeactivate').hidden = !Platform.canEdit || !model.active;
    $('noevaluations').hidden = !!data.evaluations.length; $('evaluationtable').hidden = !data.evaluations.length;
    $('evaluationrows').replaceChildren(...data.evaluations.map(item => row([node('span', null, node('a', {href:'#evaluation/' + item.evaluation_id}, photosOf(item)), node('small', null, when(item.created_at) + ', ' + item.created_by)),
      badge(item), [score(item.map), 'num'], [score(item.map50), 'num'], [item.summary ? share(item.summary.precision) : '', 'num'], [item.summary ? share(item.summary.recall) : '', 'num']])));
    $('evaluateform').hidden = $('tryform').hidden = !Platform.canEdit || !model.can_evaluate;
    if(!$('evaluateform').hidden && (other || !versions.length)) await choices();
    again('view-model', () => showModel(id), moving(data.evaluations));
  }
  async function choices(){
    const names = model.classes.map(item => item.class_name).sort().join('\n');
    const [options, sets] = await Promise.all([call('/training/runs/options'), call('/annotation/datasets/summary')]);
    versions = options.versions.filter(item => [...item.categories].sort().join('\n') === names);
    const parts = versions.flatMap(item => ['test', 'val', 'train'].filter(split => item.splits[split]).map(split =>
      new Option(item.dataset + ', version ' + item.version_name + ', ' + plural(item.splits[split], SPLIT[split] + ' photo', SPLIT[split] + ' photos'), item.version_id + '/' + split)));
    $('evaluatephotos').replaceChildren(...parts);
    $('evaluatenone').hidden = !!parts.length; $('evaluatefields').hidden = !parts.length;
    const usable = sets.datasets.filter(item => item.images);
    $('trydataset').replaceChildren(new Option('Choose a dataset', ''), ...usable.map(item => new Option(item.name, item.dataset_id)));
    chosen.clear(); images = []; paintImages();
  }
  async function evaluate(event){
    event.preventDefault();
    const [version, split] = $('evaluatephotos').value.split('/');
    await begin($('evaluatestart'), {version_id:version, split:split});
  }
  async function begin(control, body){
    if(control.disabled) return;
    control.disabled = true;
    try{ say(''); Platform.go('evaluation/' + (await post(EVALUATIONS, {confirm:true, model_id:model.model_id, ...body})).evaluation.evaluation_id); }
    catch(error){ fail(error); }
    finally{ control.disabled = false; if(control === $('trystart')) paintChosen(); }
  }
  async function loadImages(){
    const id = $('trydataset').value;
    chosen.clear(); offset = 0; images = [];
    if(id){ const found = (await call('/annotation/datasets/' + encodeURIComponent(id) + '/images')).images; if($('trydataset').value !== id) return; images = found; }
    paintImages();
  }
  function paintImages(){
    $('tryimages').replaceChildren(...images.slice(offset, offset + PAGE).map(item => {
      const box = node('input', {type:'checkbox', checked:chosen.has(item.image_id), onchange:() => { if(box.checked) chosen.add(item.image_id); else chosen.delete(item.image_id); paintChosen(); }});
      return node('label', {className:'tile'}, node('img', {src:'/annotation/images/' + item.image_id + '/thumbnail', loading:'lazy', alt:''}), node('b', {title:item.filename}, Platform.short(item.filename, 24)), box);
    }));
    $('trypages').hidden = images.length <= PAGE;
    $('tryprevious').disabled = !offset; $('trynext').disabled = offset + PAGE >= images.length;
    $('tryrange').textContent = count(offset + 1) + ' to ' + count(Math.min(offset + PAGE, images.length)) + ' of ' + count(images.length);
    paintChosen();
  }
  function paintChosen(){
    $('trystart').disabled = !chosen.size || chosen.size > MOST;
    $('trychosen').textContent = !$('trydataset').value ? '' : chosen.size > MOST ? 'Choose at most ' + MOST + ' images.' : chosen.size ? plural(chosen.size, 'image', 'images') + ' chosen' : 'Choose up to ' + MOST + ' images.';
  }
  const turn = step => { offset = Math.max(0, offset + step * PAGE); paintImages(); };

  Platform.view('models', {needsProject:true, show:show});
  Platform.view('model', {needsProject:true, under:'models', show:showModel});
  $('comparephotos').onchange = () => comparison().catch(fail);
  $('modelstation').onclick = () => ask({title:'Add the station\'s D-FINE model?', action:'Add model',
    text:'A copy of the model that inspection uses now joins this project, so that you can compare new models with it. The station keeps its own file.',
    run: async () => { await post(API + '/from-station', {confirm:true}); await show(); }});
  $('modelactivate').onclick = async () => { let expected; try{ expected = (await call(API + '/overview')).expected; }catch(error){ fail(error); return; }
    ask({title:'Make this the active model?', action:'Activate', text:'It replaces the active model of this project.' + effect(model, expected), fields:reason,
    run: async values => { await post(API + '/' + model.model_id + '/activate', {confirm:true, tool_id:'tool_001', ...values}); await showModel(model.model_id); }}); };
  $('modeldeactivate').onclick = deactivate;
  $('evaluateform').onsubmit = evaluate;
  $('tryform').onsubmit = event => { event.preventDefault(); begin($('trystart'), {dataset_id:$('trydataset').value, image_ids:[...chosen]}); };
  $('trydataset').onchange = () => loadImages().catch(fail);
  $('tryprevious').onclick = () => turn(-1); $('trynext').onclick = () => turn(1);
})();
