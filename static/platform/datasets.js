'use strict';
(function(){
  const {$, say, call, send, post, node, row, button, number, photo, meter, when, count, percent, ask} = Platform;
  const API = '/annotation/datasets', PAGE = 60;
  const SPLIT = {train:'Train', valid:'Validation', test:'Test', capture:'No split'};
  const STATE = {unannotated:'Not annotated', pending:'Needs review', reviewed:'Reviewed', rejected:'Rejected only'};
  const STATUS = {active:'Active', importing:'Import not finished', copying:'Copying', archived:'Archived'};
  const FORMAT = {coco:'COCO', yolo:'YOLO', images:'Images only'};
  const VIEWS = [['GENERAL','General'],['LHS','LHS'],['TOP','TOP'],['RHS','RHS']];
  const VIEW = {GENERAL:'All camera views', LHS:'Left side', TOP:'Top', RHS:'Right side'};
  let list = [], current = null, offset = 0, removedView = false, chosen = new Set(), timer = null, request = 0;

  // List --------------------------------------------------------------------
  async function showList(){
    clearTimeout(timer);
    list = (await call(API + '/summary')).datasets;
    paintList();
    if(list.some(item => item.copy && item.copy.running)) timer = setTimeout(() => { if(!$('view-datasets').hidden) showList().catch(fail); }, 1500);
  }
  const fail = error => say(error.message, true);
  function paintList(){
    const text = $('datasetsearch').value.trim().toLowerCase(), status = $('datasetstatus').value, view = $('datasetview').value;
    const found = list.filter(item => (status === 'all' || (item.status === 'archived') === (status === 'archived')) && (!view || item.view === view)
      && (!text || [item.name, item.description, ...item.classes.map(c => c.class_name)].join(' ').toLowerCase().includes(text)));
    $('datasettable').hidden = !found.length;
    $('nodatasets').hidden = !!found.length;
    $('nodatasets').textContent = list.length ? 'No dataset matches these filters.' : 'No datasets yet. Import one to start.';
    $('datasets').replaceChildren(...found.map(item => {
      const words = node('div', null, node('a', {href:'#dataset/' + item.dataset_id}, item.name), node('small', null, item.description || VIEW[item.view] || item.view));
      const name = node('div', {className:'withphoto'}, item.covers.length ? photo(item.covers[0]) : node('span', {className:'nophoto'}, Platform.icon('image')), words);
      return row([name, statusCell(item), [count(item.images), 'num'],
        node('span', null, meter(item.images ? item.annotated / item.images : 0), percent(item.annotated, item.images)),
        [count(item.annotations), 'num'], [count(item.pending_annotations), 'num'], [count(item.classes.length), 'num'], item.latest_version || 'None',
        FORMAT[item.format] || 'Made here', when(item.created_at)]);
    }));
  }
  function statusCell(item){
    if(!item.copy) return node('span', {className:'badge ' + item.status}, STATUS[item.status] || item.status);
    if(item.copy.running) return node('span', {className:'badge'}, 'Copying ' + count(item.copy.done) + ' of ' + count(item.copy.total));
    const box = node('div', null, node('span', {className:'badge failed'}, 'Copy stopped'));
    if(Platform.canEdit) box.append(' ', button('Continue', async () => {
      try{ await post(API + '/' + item.dataset_id + '/resume-copy'); await showList(); }catch(error){ fail(error); }
    }, 'Continue copying ' + item.name));
    return box;
  }

  // One dataset -------------------------------------------------------------
  const url = path => API + '/' + encodeURIComponent(current.dataset.dataset_id) + (path || '');
  async function showOne(id){
    clearTimeout(timer);
    if(!current || current.dataset.dataset_id !== id){
      offset = 0; removedView = false; chosen.clear();
      ['imagesearch','imagesplit','imagestate','imagecategory'].forEach(name => { $(name).value = ''; });
      $('images').replaceChildren();
    }
    const [stats, versions] = await Promise.all([call(API + '/' + encodeURIComponent(id) + '/statistics'),
      call('/annotation/coco-master/versions?dataset_id=' + encodeURIComponent(id))]);
    current = stats.statistics;
    paintOne(versions.versions);
    await loadImages();
  }
  const refresh = () => showOne(current.dataset.dataset_id);
  async function change(work, done){
    try{ say(''); await work(); await refresh(); if(done) say(done); }
    catch(error){ fail(error); }
  }

  function paintOne(versions){
    const {dataset, images, annotations, splits, categories} = current;
    const editable = Platform.canEdit && dataset.status !== 'archived' && dataset.status !== 'copying';
    $('datasetname').textContent = dataset.name;
    $('datasetbadge').textContent = STATUS[dataset.status] || dataset.status; $('datasetbadge').className = 'badge ' + dataset.status;
    $('datasetabout').textContent = [dataset.description, 'View: ' + dataset.view, 'Format: ' + (FORMAT[dataset.format] || 'made here'),
      'Created ' + when(dataset.created_at) + (dataset.created_by ? ' by ' + dataset.created_by : '')].filter(Boolean).join(' · ');
    document.querySelectorAll('.change').forEach(item => { item.hidden = !editable; });
    $('datasetadd').href = '#import/' + dataset.dataset_id;
    $('datasetannotate').href = '#studio/' + dataset.dataset_id;
    $('datasetreview').href = '#review/' + dataset.dataset_id;
    $('datasetreview').hidden = !annotations.total || dataset.status === 'copying';
    $('datasetexport').href = '#export/' + dataset.dataset_id;
    $('datasetexport').hidden = !images.total || dataset.status === 'copying';
    $('datasetaudit').href = url('/audit.csv');
    $('datasetannotate').hidden = !images.total || dataset.status === 'copying';
    $('datasetarchive').hidden = !(editable && Platform.isAdmin);
    $('datasetrestore').hidden = !(Platform.canEdit && dataset.status === 'archived');
    const annotated = images.states.pending + images.states.reviewed;
    $('datasetnumbers').replaceChildren(
      number('Images', count(images.total), images.removed ? count(images.removed) + ' removed' : 'in this dataset', 'image'),
      number('Annotated', count(annotated), percent(annotated, images.total) + ' of images', 'done'),
      number('Not annotated', count(images.total - annotated), 'photos left', 'open'),
      number('Annotations', count(annotations.total), count(annotations.statuses.accepted) + ' accepted, ' + count(annotations.statuses.rejected) + ' rejected', 'data'),
      number('Annotations to review', count(annotations.statuses.draft - annotations.corrections),
        images.corrections ? count(images.corrections) + (images.corrections === 1 ? ' image needs correction' : ' images need correction') : 'waiting', 'review'),
      number('Categories', count(categories.length), categories.slice(0, 3).map(item => item.class_name).join(', '), 'tag'));
    paintCategories(editable);
    paintSplits();
    paintVersions(versions);
    $('sizes').replaceChildren(...bars([['Small, under 32 × 32 px', annotations.sizes.small], ['Medium, up to 96 × 96 px', annotations.sizes.medium], ['Large', annotations.sizes.large]]));
    $('states').replaceChildren(...bars(Object.keys(STATE).map(name => [STATE[name], images.states[name]])));
    $('dimensions').replaceChildren(...bars(images.dimensions.map(item => [item.width + ' × ' + item.height + ' px', item.images])));
    $('historyrows').replaceChildren(...current.history.map(item => row([when(item.created_at), Platform.actionName(item.action), item.detail, item.actor])));
    $('nohistory').hidden = !!current.history.length; $('historytable').hidden = $('historytable').parentNode.hidden = !current.history.length;
    const picked = $('imagecategory').value;
    $('imagecategory').replaceChildren(new Option('Any category', ''), ...categories.map(item => new Option(item.class_name, item.class_id)));
    $('imagecategory').value = categories.some(item => String(item.class_id) === picked) ? picked : '';
  }
  function bars(items){
    const most = Math.max(1, ...items.map(item => item[1]));
    return items.map(([label, total]) => row([label, [meter(total / most), 'bar'], [count(total), 'num']]));
  }

  function paintCategories(editable){
    const items = current.categories, most = Math.max(1, ...items.map(item => item.total));
    $('categorytable').replaceChildren(...items.map(item => {
      const actions = node('span', {className:'links'});
      if(editable) actions.append(button('Rename', () => rename(item), 'Rename ' + item.class_name),
        button('Delete', () => removeCategory(item), 'Delete ' + item.class_name));
      return row([item.class_name, [meter(item.total / most), 'bar'], [count(item.total), 'num'], [count(item.splits.train), 'num'],
        [count(item.splits.valid), 'num'], [count(item.splits.test), 'num'], [count(item.splits.capture), 'num'], actions]);
    }));
  }
  const rename = item => ask({title:'Rename category', action:'Rename', fields:[{name:'name', label:'Name', value:item.class_name}],
    text:'All annotations in this category get the new name. Published versions keep the old one.',
    run: async values => { await send('PATCH', url('/categories/' + item.class_id), values); await refresh(); }});
  const removeCategory = item => ask({title:'Delete ' + item.class_name + '?', action:'Delete', danger:true,
    text:'Only an unused category can be deleted. Categories after it move up by one ID.',
    run: async () => { await send('DELETE', url('/categories/' + item.class_id)); await refresh(); }});

  function paintSplits(){
    const total = current.images.total;
    $('splitrows').replaceChildren(...Object.keys(SPLIT).map(name => [name, current.splits[name]]).filter(([name, item]) => name !== 'capture' || item.images).map(([name, item]) =>
      row([SPLIT[name], [meter(total ? item.images / total : 0), 'bar'], [count(item.images), 'num'], [percent(item.images, total), 'num'], [count(item.annotations), 'num']])));
    const last = current.last_split;
    $('lastsplit').hidden = !last;
    if(last) $('lastsplit').textContent = 'Last split: ' + ['train','val','test'].map(name => Math.round(last.ratios[name] * 1000) / 10).join(' / ')
      + ' %, seed ' + last.seed + ', ' + (last.scope === 'all' ? 'all images' : 'images without a split') + ', by ' + last.created_by + ' on ' + when(last.created_at) + '.';
  }
  function split(event){
    event.preventDefault();
    const values = ['train','val','test'].map(name => Number($('split' + name).value));
    if(Math.abs(values[0] + values[1] + values[2] - 100) > 0.001){ say('The three percentages must add up to 100.', true); return; }
    const body = {confirm:true, seed:Number($('splitseed').value), scope:$('splitscope').value,
      ratios:{train:values[0] / 100, val:values[1] / 100, test:values[2] / 100}};
    ask({title:'Apply this split?', action:'Apply split',
      text:body.scope === 'all' ? 'Every image in this dataset gets a new split. The current split is replaced.' : 'Images without a split get one. Other images stay where they are.',
      run: async () => {
        const result = (await post(url('/splits'), body)).split;
        await refresh();
        say(count(result.assigned) + ' images were assigned.' + (result.empty.length ? ' Still empty: ' + result.empty.map(name => SPLIT[name].toLowerCase()).join(', ') + '.' : ''), !!result.empty.length);
      }});
  }

  function paintVersions(versions){
    $('noversions').hidden = !!versions.length; $('versiontable').hidden = !versions.length;
    $('versionrows').replaceChildren(...versions.slice().reverse().map(item =>
      row([item.version_name, [count(item.image_count), 'num'], [count(item.annotation_count), 'num'], when(item.created_at)])));
  }
  const publish = () => ask({title:'Create a version', action:'Create version', fields:[{name:'version_name', label:'Version name', value:''}],
    text:'A version is a fixed copy of the accepted annotations with the current split. It cannot be edited later.'
      + (current.annotations.statuses.draft || current.images.corrections ? ' Some images are not completely reviewed. What is not accepted on them will be missing in this version.' : ''),
    run: async values => {
      await post('/annotation/coco-master/publish', {confirm:true, dataset_id:current.dataset.dataset_id, version_name:values.version_name, split_mode:'preserve'});
      await refresh(); say('Version ' + values.version_name.trim() + ' was created.');
    }});

  // Images ------------------------------------------------------------------
  async function loadImages(){
    const mine = ++request;
    let data;
    if(removedView) data = await call(url('/images/removed?limit=' + PAGE + '&offset=' + offset));
    else{
      const query = new URLSearchParams({offset:offset, limit:PAGE, search:$('imagesearch').value.trim(), split:$('imagesplit').value, state:$('imagestate').value});
      if($('imagecategory').value !== '') query.set('category', $('imagecategory').value);
      data = await call(url('/browse?' + query));
    }
    if(mine !== request) return;  // A newer filter or page was chosen meanwhile.
    if(!data.images.length && offset){ offset = Math.max(0, Math.floor((data.total - 1) / PAGE) * PAGE); return loadImages(); }
    const present = new Set(data.images.map(item => item.image_id));
    chosen.forEach(id => { if(!present.has(id)) chosen.delete(id); });
    const editable = !$('datasetedit').hidden;
    $('images').replaceChildren(...data.images.map(item => tile(item, editable)));
    $('noimages').hidden = !!data.images.length;
    $('noimages').textContent = removedView ? 'No removed images.' : 'No images match.';
    $('imagefilters').hidden = removedView;
    $('showremoved').hidden = !removedView && !current.images.removed;
    $('showremoved').textContent = removedView ? 'Back to images' : 'Show ' + count(current.images.removed) + ' removed images';
    $('range').textContent = data.total ? count(offset + 1) + ' to ' + count(offset + data.images.length) + ' of ' + count(data.total) : '';
    $('previous').disabled = !offset; $('next').disabled = offset + data.images.length >= data.total;
    $('pages').hidden = data.total <= PAGE;
    paintChosen();
  }
  function tile(item, editable){
    const label = node('label', {className:'tile'});
    if(removedView){
      label.append(node('span', {className:'nothumb'}, 'Removed'));
    }else{
      label.append(node('img', {src:'/annotation/images/' + item.image_id + '/thumbnail', loading:'lazy', alt:''}));
    }
    if(editable){
      const box = node('input', {type:'checkbox', checked:chosen.has(item.image_id), onchange:() => {
        if(box.checked) chosen.add(item.image_id); else chosen.delete(item.image_id);
        paintChosen();
      }});
      box.setAttribute('aria-label', 'Choose ' + item.filename);
      label.append(box);
    }
    label.append(node('b', {title:item.filename}, removedView ? Platform.short(item.filename, 22)
      : node('a', {href:'#studio/' + current.dataset.dataset_id + '/' + item.image_id}, Platform.short(item.filename, 22))), node('small', null, removedView
      ? count(item.annotation_count) + ' annotations, removed by ' + item.removed_by
      : SPLIT[item.split] + ' · ' + (item.needs_correction ? 'Needs correction' : STATE[item.state]) + ' · ' + count(item.draft_count + item.accepted_count + item.rejected_count)));
    return label;
  }
  function paintChosen(){
    const editable = !$('datasetedit').hidden;
    $('bulk').hidden = !editable || !$('images').children.length;
    $('chosen').textContent = count(chosen.size) + ' chosen';
    const boxes = $('images').querySelectorAll('input');
    $('chooseall').textContent = chosen.size && chosen.size === boxes.length ? 'Choose none' : 'Choose all on this page';
    ['moveto','remove'].forEach(id => { $(id).hidden = removedView; });
    $('putback').hidden = !removedView;
    ['moveto','remove','putback'].forEach(id => { $(id).disabled = !chosen.size; });
  }
  const filtered = () => { offset = 0; chosen.clear(); loadImages().catch(fail); };
  const page = step => { offset = Math.max(0, offset + step * PAGE); chosen.clear(); loadImages().catch(fail); };

  // Wiring ------------------------------------------------------------------
  Platform.view('datasets', {needsProject:true, show:showList});
  Platform.view('dataset', {needsProject:true, show:showOne});
  $('datasetsearch').oninput = paintList; $('datasetstatus').onchange = paintList; $('datasetview').onchange = paintList;
  $('datasetedit').onclick = () => ask({title:'Edit dataset', action:'Save', fields:[
    {name:'name', label:'Name', value:current.dataset.name}, {name:'view', label:'Camera view', value:current.dataset.view, options:VIEWS},
    {name:'description', label:'Description', value:current.dataset.description, long:true, max:2000}],
    run: async values => { await send('PATCH', url(), values); await refresh(); }});
  $('datasetcopy').onclick = () => ask({title:'Duplicate dataset', action:'Duplicate', fields:[{name:'name', label:'Name of the copy', value:(current.dataset.name + ' copy').slice(0, 80)}],
    text:'The copy gets its own images and annotations. Changing one does not change the other.',
    run: async values => { await post(url('/duplicate'), values); Platform.go('datasets'); }});
  $('datasetarchive').onclick = () => ask({title:'Archive ' + current.dataset.name + '?', action:'Archive', danger:true,
    text:'The dataset is hidden from annotation and training. Nothing is deleted, and you can restore it.',
    run: async () => { await send('DELETE', url()); await refresh(); }});
  $('datasetrestore').onclick = () => change(() => post(url('/restore')), 'The dataset was restored.');
  $('categoryadd').onclick = () => ask({title:'Add category', action:'Add', fields:[{name:'name', label:'Name', value:''}],
    run: async values => { await post(url('/categories'), values); await refresh(); }});
  $('splitform').onsubmit = split;
  $('versioncreate').onclick = publish;
  let typing = null;
  $('imagesearch').oninput = () => { clearTimeout(typing); typing = setTimeout(filtered, 250); };
  ['imagesplit','imagestate','imagecategory'].forEach(id => { $(id).onchange = filtered; });
  $('previous').onclick = () => page(-1); $('next').onclick = () => page(1);
  $('showremoved').onclick = () => { removedView = !removedView; filtered(); };
  $('chooseall').onclick = () => {
    const boxes = [...$('images').querySelectorAll('input')], all = chosen.size !== boxes.length;
    boxes.forEach(box => { if(box.checked !== all) box.click(); });
  };
  $('moveto').onclick = () => ask({title:'Change split', action:'Change split', fields:[{name:'split', label:'Move ' + count(chosen.size) + ' images to', value:'train', options:Object.entries(SPLIT)}],
    run: async values => { await post(url('/images/split'), {image_ids:[...chosen], split:values.split}); chosen.clear(); await refresh(); }});
  $('remove').onclick = () => ask({title:'Remove ' + count(chosen.size) + ' images?', action:'Remove images', danger:true,
    text:'The images and their annotations leave this dataset. You can put them back later. Published versions do not change.',
    run: async () => { await post(url('/images/remove'), {image_ids:[...chosen]}); chosen.clear(); await refresh(); }});
  $('putback').onclick = () => {
    let result;
    change(async () => { result = await post(url('/images/restore'), {image_ids:[...chosen]}); chosen.clear(); if(!result.skipped.length && result.restored === current.images.removed) removedView = false; })
      .then(() => { if(result) say(count(result.restored) + ' images were put back.' + result.skipped.map(item => ' ' + item.filename + ': ' + item.reason).join(''), !!result.skipped.length); });
  };
})();
