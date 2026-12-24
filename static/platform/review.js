'use strict';
// Dataset Review: a page of images with their annotations close up, and accepting many at once.
(function(){
  const {$, say, call, post, node, count, ask} = Platform, S = AnnotationShapes;
  const PAGE = 24, CLOSE_UPS = 24, NONE = {review:'Nothing is waiting for review.', correction:'Nothing needs correction.'};
  let dataset = null, page = null, classes = [], offset = 0, request = 0;
  const chosen = new Set();
  const fail = error => say(error.message, true);
  const url = path => '/annotation/datasets/' + encodeURIComponent(dataset.dataset_id) + path;
  const plural = (total, one, many) => count(total) + ' ' + (total === 1 ? one : many);

  async function show(datasetId){
    const mine = ++request;
    $('reviewpick').hidden = !!datasetId; $('review').hidden = true;
    const all = (await call('/annotation/datasets/summary')).datasets;
    if(mine !== request) return;
    if(!datasetId) return pick(all);
    const found = all.find(item => item.dataset_id === datasetId);
    if(!found) throw new Error('This dataset was not found in the open project.');
    if(!dataset || dataset.dataset_id !== datasetId){ offset = 0; $('reviewstate').value = 'review'; $('reviewsplit').value = ''; $('reviewcategory').value = ''; }
    dataset = found; classes = found.classes;
    const picked = $('reviewcategory').value;
    $('reviewcategory').replaceChildren(new Option('Any', ''), ...classes.map(item => new Option(item.class_name, item.class_id)));
    $('reviewcategory').value = classes.some(item => String(item.class_id) === picked) ? picked : '';
    $('reviewname').textContent = 'Review ' + dataset.name;
    $('reviewdataset').href = '#dataset/' + datasetId;
    await load();
    $('review').hidden = false;
  }
  function pick(all){
    const items = all.filter(item => item.status === 'active' && item.annotations);
    $('reviewpicktext').textContent = items.length ? 'Choose a dataset to review.' : 'No dataset has annotations yet.';
    $('reviewdatasets').replaceChildren(...items.map(item => node('a', {className:'pick', href:'#review/' + item.dataset_id}, node('b', null, item.name),
      node('span', null, plural(item.pending_annotations, 'annotation', 'annotations') + ' to review' + (item.correction_images ? ', ' + plural(item.correction_images, 'image needs', 'images need') + ' correction' : '')))));
  }
  async function load(){
    const mine = ++request;
    const query = new URLSearchParams({offset:offset, limit:PAGE, state:$('reviewstate').value, split:$('reviewsplit').value});
    if($('reviewcategory').value !== '') query.set('category', $('reviewcategory').value);
    const data = await call(url('/review?' + query));
    if(mine !== request) return;
    if(!data.images.length && data.total){ offset = Math.floor((data.total - 1) / PAGE) * PAGE; return load(); }
    page = data; chosen.clear();
    $('reviewimages').replaceChildren(...data.images.map(tile));
    $('reviewnone').hidden = !!data.images.length;
    $('reviewnone').textContent = NONE[$('reviewstate').value] || 'No images match.';
    $('reviewpages').hidden = data.total <= PAGE;
    $('reviewprevious').disabled = !offset; $('reviewnext').disabled = offset + data.images.length >= data.total;
    $('reviewrange').textContent = data.total ? count(offset + 1) + ' to ' + count(offset + data.images.length) + ' of ' + count(data.total) : '';
    paintChosen();
  }

  // Drafts that accepting many at once will take. The server decides again.
  const ready = image => image.sent_back ? [] : image.annotations.filter(item => item.status === 'draft' && !item.needs_correction);
  const editable = () => Platform.canEdit && dataset.status === 'active';
  function tile(image){
    const open = '#studio/' + dataset.dataset_id + '/' + image.image_id + '/' + $('reviewstate').value;
    const drafts = image.annotations.filter(item => item.status === 'draft' && !item.needs_correction), byModel = drafts.filter(item => item.made_by_model).length;
    const item = node('div', {className:'tile'},
      node('a', {className:'preview', href:open}, node('img', {src:'/annotation/images/' + image.image_id + '/thumbnail', loading:'lazy', alt:'Open ' + image.filename}), outlines(image)),
      closeUps(image, open),
      node('b', {title:image.filename}, node('a', {href:open}, Platform.short(image.filename, 34))),
      node('small', null, plural(image.annotations.length, 'annotation', 'annotations') + ', ' + count(drafts.length) + ' to review'),
      byModel ? node('small', null, count(byModel) + ' made by SAM2') : '',
      image.needs_correction ? node('small', {className:'warning-text'}, 'Needs correction') : '');
    if(editable() && ready(image).length){
      const box = node('input', {type:'checkbox', onchange:() => { if(box.checked) chosen.add(image.image_id); else chosen.delete(image.image_id); paintChosen(); }});
      box.setAttribute('aria-label', 'Choose ' + image.filename);
      item.append(box);
    }
    return item;
  }
  // The parts are small in the photo, so what is still open is also shown close up.
  function closeUps(image, open){
    const items = image.annotations.filter(item => $('reviewstate').value === 'review' ? item.status === 'draft' && !item.needs_correction : item.status !== 'rejected');
    if(!items.length) return '';
    const shown = items.slice(0, CLOSE_UPS), ids = shown.map(item => item.annotation_id).join(',');
    const sheet = node('img', {src:'/annotation/images/' + image.image_id + '/close-ups?v=' + page.seen + '&ids=' + ids, loading:'lazy', alt:''});
    sheet.style.aspectRatio = '3 / ' + Math.ceil(shown.length / 3);  // Keeps its place while it loads.
    const names = node('span', {className:'names'}, ...shown.map(item => {
      const name = node('span', {title:item.class_name}, node('i', null, item.class_name));
      name.firstChild.style.borderColor = Platform.colour(classes.findIndex(entry => entry.class_name === item.class_name));
      return name;
    }));
    return node('a', {className:'closeups', href:open}, sheet, names, items.length > shown.length ? node('small', null, 'and ' + count(items.length - shown.length) + ' more, open the image to see them') : '');
  }
  function outlines(image){
    const make = (tag, values) => { const part = document.createElementNS('http://www.w3.org/2000/svg', tag); Object.entries(values).forEach(([name, value]) => part.setAttribute(name, value)); return part; };
    // The same fit as the picture: centred, with its own proportions.
    const svg = make('svg', {viewBox:'0 0 ' + image.width + ' ' + image.height, 'aria-hidden':'true'});
    image.annotations.forEach(row => {
      const shape = S.shapeOf(row), c = S.corners(shape.box, image.width, image.height);
      const points = shape.polygon ? shape.polygon.map(([x, y]) => [x * image.width, y * image.height]) : [[c.left, c.top], [c.right, c.top], [c.right, c.bottom], [c.left, c.bottom]];
      const outline = make('polygon', {points:points.map(point => point.join(',')).join(' '), fill:'none', 'stroke-width':2, 'vector-effect':'non-scaling-stroke',
        stroke:Platform.colour(classes.findIndex(item => item.class_name === row.class_name)), 'stroke-dasharray':row.status === 'accepted' ? 'none' : '6 3', opacity:row.status === 'rejected' ? .45 : 1});
      const title = make('title', {}); title.textContent = row.class_name; outline.append(title);
      svg.append(outline);
    });
    return svg;
  }
  const boxes = () => [...$('reviewimages').querySelectorAll('input')];
  const chosenAnnotations = () => page.images.filter(image => chosen.has(image.image_id)).reduce((total, image) => total + ready(image).length, 0);
  const byModel = () => page.images.filter(image => chosen.has(image.image_id)).reduce((total, image) => total + ready(image).filter(item => item.made_by_model).length, 0);
  function paintChosen(){
    const all = boxes().length;
    $('reviewbulk').hidden = !all;
    $('reviewall').textContent = all && chosen.size === all ? 'Choose none' : 'Choose all on this page';
    $('reviewaccept').disabled = !chosen.size;
    $('reviewchosen').textContent = chosen.size ? plural(chosen.size, 'image', 'images') + ' chosen, ' + plural(chosenAnnotations(), 'annotation', 'annotations') : 'Choose the images you checked.';
  }
  const accept = () => ask({title:'Accept ' + plural(chosenAnnotations(), 'annotation', 'annotations') + '?', action:'Accept',
    text:'This covers all categories on ' + plural(chosen.size, 'chosen image', 'chosen images') + '.' + (byModel() ? ' SAM2 made ' + count(byModel()) + ' of them, so look at the close-ups first.' : '') + ' Accepted annotations are used for new versions and training.',
    run: async () => {
      const result = await post(url('/review/accept'), {confirm:true, image_ids:[...chosen], seen:page.seen, include_model:true}), left = result.left;
      await load();
      Platform.flow.refresh();
      say(['Accepted ' + plural(result.accepted, 'annotation', 'annotations') + ' on ' + plural(result.images, 'image', 'images') + '.',
        left.changed ? count(left.changed) + ' changed after you loaded this page and were left.' : '',
        left.needs_correction ? count(left.needs_correction) + ' need correction and were left.' : ''].filter(Boolean).join(' '));
    }});
  const filtered = () => { offset = 0; say(''); load().catch(fail); };
  const turn = step => { offset = Math.max(0, offset + step * PAGE); load().then(() => $('review').scrollIntoView()).catch(fail); };

  Platform.view('review', {needsProject:true, show:show});
  ['reviewstate','reviewcategory','reviewsplit'].forEach(id => { $(id).onchange = filtered; });
  $('reviewprevious').onclick = () => turn(-1); $('reviewnext').onclick = () => turn(1);
  $('reviewall').onclick = () => { const all = boxes(), on = chosen.size !== all.length; all.forEach(box => { if(box.checked !== on) box.click(); }); };
  $('reviewaccept').onclick = accept;
})();
