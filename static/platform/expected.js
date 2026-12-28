'use strict';
// Expected parts: one photo of a complete scooter for each camera view. Inspection looks for a part at each of its places.
(function(){
  const {$, say, call, post, node, row, button, count, when, ask} = Platform;
  const API = '/training/expected-parts', PAGE = 24, VIEWS = {LHS:'Left', TOP:'Top', RHS:'Right'};
  const fail = error => say(error.message, true);
  const parts = total => count(total) + (total === 1 ? ' part' : ' parts');
  let view = '', saved = {}, dataset = '', offset = 0, total = 0, images = [], shown = null, request = 0;

  // On the page with all models ------------------------------------------------
  function paint(expected){
    saved = expected;
    $('expectedrows').replaceChildren(...Object.entries(VIEWS).map(([key, name]) => {
      const item = saved[key];
      return row([node('b', null, name), item ? parts(item.places.length) : node('span', {className:'warning-text'}, 'Not set'),
        item ? node('span', {title:item.photo}, Platform.short(item.photo, 32), node('small', null, when(item.set_at) + ', ' + item.set_by)) : '',
        node('span', {className:'actions'}, node('a', {href:'#expected/' + key}, Platform.canEdit ? (item ? 'Change' : 'Set') : item ? 'Show' : ''),
          item && Platform.canEdit ? button('Remove', () => remove(key), 'Remove the expected parts of ' + name) : null)]);
    }));
  }
  const missing = expected => Object.keys(VIEWS).filter(key => !expected[key]).map(key => VIEWS[key]);
  // Said wherever a model is chosen: without this setting a part can be missing unnoticed.
  const warning = expected => { const names = missing(expected);
    return names.length ? ' Expected parts are not set for: ' + names.join(', ') + '. There, a missing part that the model does not recognise is not reported.' : ''; };
  const remove = key => ask({title:'Remove the expected parts of ' + VIEWS[key] + '?', action:'Remove', danger:true,
    text:'A missing part that the model does not recognise is then no longer reported for this camera.',
    run: async () => paint((await post(API + '/' + key + '/remove', {confirm:true})).expected)});

  // One camera view --------------------------------------------------------------
  async function show(key){
    if(!VIEWS[key]){ Platform.go('models'); return; }
    view = key; shown = null; offset = 0; images = []; total = 0;
    const mine = ++request;
    const [overview, sets] = await Promise.all([call('/training/models/overview'), call('/annotation/datasets/summary')]);
    if(mine !== request) return;
    saved = overview.expected;
    $('expectedname').textContent = 'Expected parts: ' + VIEWS[key];
    const usable = sets.datasets.filter(item => item.images);
    $('expecteddataset').replaceChildren(new Option('Choose a dataset', ''), ...usable.map(item => new Option(item.name, item.dataset_id)));
    const current = Platform.flow.dataset && Platform.flow.dataset.dataset_id;
    dataset = usable.some(item => item.dataset_id === current) ? current : '';
    $('expecteddataset').value = dataset; $('expectedsearch').value = '';
    const item = saved[key];
    $('expectedreach').value = item ? String(item.reach) : '0.05';
    if(![...$('expectedreach').options].some(option => option.selected)) $('expectedreach').value = '0.05';
    $('expectedchoose').hidden = !Platform.canEdit;
    if(item) shown = {...item, stored:true};
    picture();
    if(Platform.canEdit) await load();
  }
  async function load(){
    const mine = ++request;
    images = []; total = 0;
    if(dataset){
      const found = await call('/annotation/datasets/' + encodeURIComponent(dataset) + '/browse?' + new URLSearchParams({state:'reviewed', search:$('expectedsearch').value, offset:offset, limit:PAGE}));
      if(mine !== request) return;
      images = found.images; total = found.total;
    }
    tiles();
  }
  function tiles(){
    $('expectedimages').replaceChildren(...images.map(item => node('label', {className:'tile'}, Platform.photo(item.image_id), node('b', {title:item.filename}, Platform.short(item.filename, 24)),
      node('small', null, parts(item.accepted_count)), node('input', {type:'radio', name:'expectedphoto', checked:!!shown && shown.image_id === item.image_id, onchange:() => pick(item.image_id)}))));
    $('expectednone').hidden = !dataset || !!images.length;
    $('expectedpages').hidden = total <= PAGE;
    $('expectedprevious').disabled = !offset; $('expectednext').disabled = offset + PAGE >= total;
    $('expectedrange').textContent = total ? count(offset + 1) + ' to ' + count(offset + images.length) + ' of ' + count(total) : '';
  }
  async function pick(id){
    const mine = ++request;
    try{ const found = await call(API + '/photo/' + encodeURIComponent(id)); if(mine !== request) return; say(''); shown = found; picture(); $('expectedpreview').scrollIntoView({block:'nearest'}); }
    catch(error){ if(mine === request) fail(error); }
  }
  function picture(){
    $('expectedpreview').hidden = !shown;
    if(!shown) return;
    const make = (tag, values) => { const part = document.createElementNS('http://www.w3.org/2000/svg', tag); Object.entries(values).forEach(([name, value]) => part.setAttribute(name, value)); return part; };
    const svg = make('svg', {viewBox:'0 0 ' + shown.width + ' ' + shown.height, 'aria-hidden':'true'}), pad = shown.width / 200;
    shown.places.forEach(place => { const [x, y, w, h] = place.box;
      svg.append(make('rect', {class:'mark found', x:(x - w / 2) * shown.width - pad, y:(y - h / 2) * shown.height - pad, width:w * shown.width + 2 * pad, height:h * shown.height + 2 * pad})); });
    const image = node('img', {src:'/annotation/images/' + shown.image_id + '/file', alt:shown.photo});
    image.style.aspectRatio = shown.width + ' / ' + shown.height;
    $('expectedphoto').replaceChildren(node('span', {className:'preview photo'}, image, svg));
    $('expectedabout').textContent = parts(shown.places.length) + ' must be found. ' + shown.photo + (shown.stored ? '. This is the current setting.' : '');
    $('expectedsettings').hidden = !Platform.canEdit;
  }
  async function save(){
    const control = $('expectedsave');
    if(control.disabled || !shown) return;
    control.disabled = true;
    try{ await post(API + '/' + view, {confirm:true, image_id:shown.image_id, reach:Number($('expectedreach').value)}); Platform.go('models'); }
    catch(error){ fail(error); }
    finally{ control.disabled = false; }
  }

  Platform.expected = {paint, warning};
  Platform.view('expected', {needsProject:true, ofDataset:true, under:'models', show:show});
  $('expecteddataset').onchange = () => { dataset = $('expecteddataset').value; offset = 0; load().catch(fail); };
  $('expectedsearch').onchange = () => { offset = 0; load().catch(fail); };
  const turn = step => { offset = Math.max(0, offset + step * PAGE); load().catch(fail); };
  $('expectedprevious').onclick = () => turn(-1); $('expectednext').onclick = () => turn(1);
  $('expectedsave').onclick = save;
})();
