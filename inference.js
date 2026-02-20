// ============================================================
//  ML Model Test Harness — Config-Driven Inference Engine
//  Supports multiple models via MODEL_REGISTRY (models.js)
// ============================================================

let appConfig = null;
let model = null;
let classNames = [];
let metricsLog = [];
let currentModelId = null;

// ---- Helpers ------------------------------------------------

const $ = (id) => document.getElementById(id);

function setStatus(msg, type) {
    const el = $('status');
    if (!el) return;
    el.innerText = msg;
    el.className = 'status-bar ' + (type || '');
}

function logMetric(entry) {
    metricsLog.push(entry);
    renderMetricsTable();
}

function clearMetrics() {
    metricsLog = [];
    renderMetricsTable();
}

// ---- Model Registry -----------------------------------------

function getRegistry() {
    return (typeof MODEL_REGISTRY !== 'undefined') ? MODEL_REGISTRY : [];
}

function getRegistryEntry(id) {
    return getRegistry().find(m => m.id === id) || null;
}

function populateModelSelector() {
    const sel = $('modelSelector');
    if (!sel) return;

    sel.innerHTML = '';
    const registry = getRegistry();

    for (const entry of registry) {
        const opt = document.createElement('option');
        opt.value = entry.id;
        opt.textContent = entry.modelName;
        if (entry.status === 'placeholder') {
            opt.textContent += ' (not trained)';
        }
        sel.appendChild(opt);
    }

    // Select first ready model by default
    const firstReady = registry.find(m => m.status === 'ready');
    if (firstReady) {
        sel.value = firstReady.id;
    }
}

// ---- Model Switching ----------------------------------------

async function switchModel(modelId) {
    const entry = getRegistryEntry(modelId);
    if (!entry) {
        setStatus('Model "' + modelId + '" not found in registry.', 'error');
        return;
    }

    // Disable controls during switch
    var runBtn = $('runButton');
    var batchBtn = $('batchButton');
    if (runBtn) runBtn.disabled = true;
    if (batchBtn) batchBtn.disabled = true;

    // Dispose old model to free memory
    if (model) {
        model.dispose();
        model = null;
        console.log('Disposed previous model.');
    }

    // Check if placeholder
    if (entry.status === 'placeholder') {
        appConfig = entry;
        classNames = entry.labels || [];
        currentModelId = modelId;
        model = null;

        renderConfigPanel();
        renderModelInfo(null, null);
        resetResultPanels();
        setStatus(entry.modelName + ' — not yet trained. Drop model files into models/' + modelId + '/', 'warn');
        return;
    }

    // Load the real model
    appConfig = entry;
    classNames = entry.labels || [];
    currentModelId = modelId;

    try {
        setStatus('Loading ' + entry.modelName + '...', 'loading');
        renderConfigPanel();

        const t0 = performance.now();
        try {
            model = entry.modelFormat === 'graph'
                ? await tf.loadGraphModel(entry.modelPath)
                : await tf.loadLayersModel(entry.modelPath);
        } catch (fetchErr) {
            if (window.location.protocol === 'file:') {
                throw new Error(
                    'Cannot load model over file:// protocol. ' +
                    'Start a local server: python -m http.server 8000'
                );
            }
            throw fetchErr;
        }
        const loadTime = (performance.now() - t0).toFixed(0);

        // Validate output head vs labels
        const classOut = entry.outputs.find(o => o.type === 'classification');
        if (classOut) {
            try {
                const layer = model.getLayer(classOut.name);
                if (layer && layer.units !== classNames.length) {
                    console.warn('Output units (' + layer.units + ') != label count (' + classNames.length + ')');
                }
            } catch (_) { /* layer not found by name, skip */ }
        }

        const memInfo = tf.memory();
        renderModelInfo(loadTime, memInfo);
        resetResultPanels();

        setStatus(entry.modelName + ' ready. Upload image(s) to test.', 'ready');
        if (runBtn) runBtn.disabled = false;
        if (batchBtn) batchBtn.disabled = false;
        console.log('Loaded ' + entry.modelName + ' in ' + loadTime + 'ms. Classes:', classNames);
    } catch (err) {
        setStatus('Error loading ' + entry.modelName + ': ' + err.message, 'error');
        console.error(err);
        model = null;
        renderModelInfo(null, null);
    }
}

function resetResultPanels() {
    const canvas = $('resultCanvas');
    if (canvas) {
        canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
        canvas.style.display = 'none';
    }
    if ($('classScores')) $('classScores').innerHTML = '';
    if ($('rawOutput')) $('rawOutput').innerHTML = '';
    var banner = $('resultBanner');
    if (banner) banner.style.display = 'none';
}

function showResultBanner(cls, threshold) {
    var banner = $('resultBanner');
    if (!banner || !cls) return;

    var classEl = $('resultClass');
    var confEl = $('resultConf');
    var conf = (cls.confidence * 100).toFixed(1);
    var pass = cls.confidence >= threshold;

    classEl.textContent = cls.className;
    confEl.textContent = conf + '% confidence \u2014 ' + (pass ? 'Above' : 'Below') + ' ' + (threshold * 100).toFixed(0) + '% threshold';
    banner.className = 'card ' + (pass ? 'pass' : 'fail');
    banner.style.display = 'block';
}

// ---- Preprocessing ------------------------------------------

function preprocessImage(imgElement) {
    const [h, w] = appConfig.input.size;

    return tf.tidy(() => {
        let tensor = tf.browser.fromPixels(imgElement);
        tensor = tf.image.resizeBilinear(tensor, [h, w]);

        switch (appConfig.input.normalization) {
            case 'divide255':
                tensor = tensor.div(tf.scalar(255.0));
                break;
            case 'imagenet':
                // ImageNet mean subtraction: [123.68, 116.779, 103.939]
                const mean = tf.tensor1d([123.68, 116.779, 103.939]);
                tensor = tensor.sub(mean);
                break;
            case 'negone_to_one':
                tensor = tensor.div(tf.scalar(127.5)).sub(tf.scalar(1.0));
                break;
            // 'none' or unrecognised — pass through
        }

        return tensor.expandDims(0).toFloat();
    });
}

// ---- Inference (single image) -------------------------------

async function runInference(imgElement) {
    const t0 = performance.now();
    const memBefore = tf.memory().numBytes;

    const inputTensor = preprocessImage(imgElement);
    const predictions = model.predict(inputTensor);

    // Normalise to array
    const predArray = Array.isArray(predictions) ? predictions : [predictions];

    // Extract data from each output head
    const results = {};
    for (let i = 0; i < appConfig.outputs.length; i++) {
        const outCfg = appConfig.outputs[i];
        const data = await predArray[i].data();
        results[outCfg.name] = { config: outCfg, data: Array.from(data) };
    }

    // Dispose tensors
    inputTensor.dispose();
    predArray.forEach(t => t.dispose());

    const inferenceMs = performance.now() - t0;
    const memAfter = tf.memory().numBytes;

    return {
        results,
        inferenceMs,
        memDelta: memAfter - memBefore,
        memTotal: memAfter
    };
}

// ---- Postprocessing & Drawing -------------------------------

function interpretResults(output, imgWidth, imgHeight) {
    const interpreted = { classification: null, bbox: null, multiLabel: null };

    for (const key in output.results) {
        const head = output.results[key];

        if (head.config.type === 'classification') {
            const probs = head.data;
            let maxProb = -Infinity, maxIdx = -1;
            for (let i = 0; i < probs.length; i++) {
                if (probs[i] > maxProb) { maxProb = probs[i]; maxIdx = i; }
            }
            interpreted.classification = {
                classIndex: maxIdx,
                className: classNames[maxIdx] || ('Class ' + maxIdx),
                confidence: maxProb,
                allScores: probs.map((p, i) => ({
                    className: classNames[i] || ('Class ' + i),
                    score: p
                }))
            };
        }

        if (head.config.type === 'binary') {
            const rawScore = head.data[0];
            const positiveIdx = head.config.positiveIndex || 0;
            const negativeIdx = positiveIdx === 0 ? 1 : 0;

            const pPositive = rawScore;
            const pNegative = 1.0 - rawScore;

            const threshold = appConfig.confidenceThreshold || 0.5;
            const isPositive = pPositive >= threshold;
            const winnerIdx = isPositive ? positiveIdx : negativeIdx;
            const winnerScore = isPositive ? pPositive : pNegative;

            const allScores = classNames.map((name, i) => ({
                className: name,
                score: (i === positiveIdx) ? pPositive : pNegative
            }));

            interpreted.classification = {
                classIndex: winnerIdx,
                className: classNames[winnerIdx] || ('Class ' + winnerIdx),
                confidence: winnerScore,
                allScores: allScores
            };
        }

        if (head.config.type === 'multi_label') {
            const scores = head.data;
            const perLabelThresholds = appConfig.perLabelThresholds || {};
            const defaultThreshold = appConfig.confidenceThreshold || 0.5;
            const detectedDefects = [];

            const allScores = scores.map((s, i) => {
                const label = classNames[i] || ('Class ' + i);
                const threshold = perLabelThresholds[label] !== undefined
                    ? perLabelThresholds[label] : defaultThreshold;
                const detected = s >= threshold;
                if (detected) {
                    detectedDefects.push({ className: label, score: s, threshold: threshold });
                }
                return { className: label, score: s, threshold: threshold, detected: detected };
            });

            // Sort detected defects by score descending
            detectedDefects.sort((a, b) => b.score - a.score);

            // Use the top detected defect as the "classification" for compatibility
            if (detectedDefects.length > 0) {
                interpreted.classification = {
                    classIndex: scores.indexOf(detectedDefects[0].score),
                    className: detectedDefects.map(d => d.className).join(', '),
                    confidence: detectedDefects[0].score,
                    allScores: allScores
                };
            } else {
                interpreted.classification = {
                    classIndex: -1,
                    className: 'No defects',
                    confidence: Math.max(...scores),
                    allScores: allScores
                };
            }

            interpreted.multiLabel = {
                detectedDefects: detectedDefects,
                allScores: allScores,
                defectCount: detectedDefects.length
            };
        }

        if (head.config.type === 'bbox') {
            const coords = head.data;
            let drawX, drawY, drawW, drawH;
            const fmt = head.config.format || 'XYWH';

            if (fmt === 'XYWH') {
                const cx = coords[0] * imgWidth;
                const cy = coords[1] * imgHeight;
                drawW = coords[2] * imgWidth;
                drawH = coords[3] * imgHeight;
                drawX = cx - drawW / 2;
                drawY = cy - drawH / 2;
            } else if (fmt === 'XYXY') {
                drawX = coords[0] * imgWidth;
                drawY = coords[1] * imgHeight;
                drawW = (coords[2] - coords[0]) * imgWidth;
                drawH = (coords[3] - coords[1]) * imgHeight;
            } else if (fmt === 'YXYX') {
                drawY = coords[0] * imgHeight;
                drawX = coords[1] * imgWidth;
                drawH = (coords[2] - coords[0]) * imgHeight;
                drawW = (coords[3] - coords[1]) * imgWidth;
            }

            // Clamp to image bounds
            drawX = Math.max(0, drawX);
            drawY = Math.max(0, drawY);
            drawW = Math.min(imgWidth - drawX, drawW);
            drawH = Math.min(imgHeight - drawY, drawH);

            interpreted.bbox = { x: drawX, y: drawY, w: drawW, h: drawH, raw: coords };
        }
    }

    return interpreted;
}

function drawResult(canvas, imgElement, interpreted) {
    const ctx = canvas.getContext('2d');
    canvas.width = imgElement.naturalWidth;
    canvas.height = imgElement.naturalHeight;
    ctx.drawImage(imgElement, 0, 0, canvas.width, canvas.height);

    const cls = interpreted.classification;
    const box = interpreted.bbox;
    const ml = interpreted.multiLabel;
    const disp = appConfig.display || {};
    const threshold = appConfig.confidenceThreshold || 0.5;

    // Multi-label: draw each detected defect as a stacked label
    if (ml && ml.detectedDefects.length > 0) {
        const color = disp.boxColor || '#E05555';
        const fontSize = disp.labelFontSize || Math.max(12, Math.min(canvas.width, canvas.height) / 30);
        const lw = disp.boxLineWidth || 2;
        ctx.font = 'bold ' + fontSize + 'px sans-serif';

        let textY = fontSize + 10;
        for (const defect of ml.detectedDefects) {
            const label = defect.className + ': ' + (defect.score * 100).toFixed(1) + '%';
            const textW = ctx.measureText(label).width;
            ctx.fillStyle = color;
            ctx.fillRect(10 - lw / 2, textY - fontSize, textW + lw + 4, fontSize + 4);
            ctx.fillStyle = 'white';
            ctx.fillText(label, 12, textY);
            textY += fontSize + 8;
        }
    } else if (cls && cls.confidence >= threshold) {
        const color = disp.boxColor || '#FF0000';
        const lw = disp.boxLineWidth || Math.max(1, Math.min(canvas.width, canvas.height) / 200);
        const fontSize = Math.max(28, Math.min(canvas.width, canvas.height) / 12);

        // Bounding box (only if model has bbox output)
        if (box) {
            ctx.strokeStyle = color;
            ctx.lineWidth = lw;
            ctx.strokeRect(box.x, box.y, box.w, box.h);
        }

        // Label
        const label = cls.className + ': ' + (cls.confidence * 100).toFixed(1) + '%';
        ctx.font = 'bold ' + fontSize + 'px sans-serif';
        const textW = ctx.measureText(label).width;
        const textX = box ? box.x : 14;
        const textY = box ? Math.max(box.y - 5, fontSize + 6) : fontSize + 14;
        const pad = 8;

        ctx.fillStyle = color;
        ctx.globalAlpha = 0.85;
        ctx.fillRect(textX - pad, textY - fontSize - pad / 2, textW + pad * 2, fontSize + pad + 2);
        ctx.globalAlpha = 1.0;
        ctx.fillStyle = 'white';
        ctx.fillText(label, textX, textY);
    }

    canvas.style.display = 'block';
}

// ---- UI Renderers -------------------------------------------

function renderConfigPanel() {
    const el = $('configInfo');
    if (!el || !appConfig) return;

    const inp = appConfig.input;
    const normLabel = {
        divide255: '/ 255 -> [0, 1]',
        imagenet: 'ImageNet mean subtraction',
        negone_to_one: '/ 127.5 - 1 -> [-1, 1]',
        none: 'None (handled by model)'
    };

    let html = '<h3>Model Config</h3>';
    html += '<table>';
    html += '<tr><td>Name</td><td>' + appConfig.modelName + '</td></tr>';
    html += '<tr><td>Version</td><td>' + (appConfig.modelVersion || '—') + '</td></tr>';
    html += '<tr><td>Status</td><td class="status-' + (appConfig.status || 'ready') + '">' + (appConfig.status || 'ready').toUpperCase() + '</td></tr>';
    html += '<tr><td>Input</td><td>' + inp.size[0] + ' x ' + inp.size[1] + ' x ' + inp.channels + '</td></tr>';
    html += '<tr><td>Normalization</td><td>' + (normLabel[inp.normalization] || inp.normalization) + '</td></tr>';
    html += '<tr><td>Threshold</td><td>' + (appConfig.confidenceThreshold * 100) + '%</td></tr>';
    html += '<tr><td>Outputs</td><td>' + appConfig.outputs.map(o => o.name + ' (' + o.type + ')').join(', ') + '</td></tr>';
    html += '<tr><td>Labels</td><td>' + classNames.join(', ') + '</td></tr>';
    html += '</table>';
    el.innerHTML = html;
}

function renderModelInfo(loadTimeMs, memInfo) {
    const el = $('modelInfo');
    if (!el) return;

    if (!loadTimeMs || !memInfo) {
        el.innerHTML = '<h3>Model Stats</h3><p style="color:#667; font-size:0.85em;">No model loaded.</p>';
        return;
    }

    let html = '<h3>Model Stats</h3>';
    html += '<table>';
    html += '<tr><td>Load Time</td><td>' + loadTimeMs + ' ms</td></tr>';
    html += '<tr><td>Classes</td><td>' + classNames.length + '</td></tr>';
    html += '<tr><td>Tensors</td><td>' + memInfo.numTensors + '</td></tr>';
    html += '<tr><td>Memory</td><td>' + (memInfo.numBytes / 1024 / 1024).toFixed(2) + ' MB</td></tr>';
    html += '</table>';
    el.innerHTML = html;
}

function renderClassScores(allScores) {
    const el = $('classScores');
    if (!el || !allScores) return;

    const isMultiLabel = appConfig && appConfig.outputs &&
        appConfig.outputs.some(o => o.type === 'multi_label');

    let html = '<h3>' + (isMultiLabel ? 'Defect Scores (per-label thresholds)' : 'Per-Class Confidence') + '</h3>';
    html += '<div class="score-bars">';
    const sorted = [...allScores].sort((a, b) => b.score - a.score);
    for (const s of sorted) {
        const pct = (s.score * 100).toFixed(1);
        const barW = Math.max(1, s.score * 100);
        const detected = s.detected;
        const barColor = isMultiLabel
            ? (detected ? 'linear-gradient(90deg, #c04040, #e06060)' : 'linear-gradient(90deg, #2a8855, #40c080)')
            : 'linear-gradient(90deg, #2a8855, #40c080)';
        const labelStyle = detected ? 'color:#f08080; font-weight:600;' : '';
        const thresholdMarker = (isMultiLabel && s.threshold !== undefined)
            ? '<div style="position:absolute;left:' + (s.threshold * 100) + '%;top:0;bottom:0;width:2px;background:#fff8;"></div>'
            : '';
        html += '<div class="score-row">';
        html += '<span class="score-label" style="' + labelStyle + '">' + s.className + (detected ? ' !' : '') + '</span>';
        html += '<div class="score-track" style="position:relative;">' + thresholdMarker + '<div class="score-fill" style="width:' + barW + '%;background:' + barColor + ';"></div></div>';
        html += '<span class="score-value">' + pct + '%</span>';
        html += '</div>';
    }
    html += '</div>';
    el.innerHTML = html;
}

function renderRawOutput(output) {
    const el = $('rawOutput');
    if (!el) return;

    let html = '<h3>Raw Output</h3><pre>';
    for (const key in output.results) {
        const head = output.results[key];
        html += key + ' (' + head.config.type + '):\n';
        html += '  [' + head.data.map(v => v.toFixed(6)).join(', ') + ']\n\n';
    }
    html += '</pre>';
    el.innerHTML = html;
}

function renderMetricsTable() {
    const el = $('metricsLog');
    if (!el) return;

    if (metricsLog.length === 0) {
        el.innerHTML = '';
        return;
    }

    const isMultiLabel = appConfig && appConfig.outputs &&
        appConfig.outputs.some(o => o.type === 'multi_label');

    let html = '<h3>Results Log — ' + (appConfig ? appConfig.modelName : '') + '</h3>';
    html += '<table class="metrics-table">';

    if (isMultiLabel) {
        html += '<tr><th>#</th><th>File</th><th>Detected Defects</th><th>Top Score</th><th>Inference</th><th>Defects</th></tr>';
    } else {
        html += '<tr><th>#</th><th>File</th><th>Class</th><th>Confidence</th><th>Inference</th><th>Above Threshold</th></tr>';
    }

    for (let i = 0; i < metricsLog.length; i++) {
        const m = metricsLog[i];
        if (isMultiLabel) {
            const hasDefects = m.defectCount > 0;
            html += '<tr class="' + (hasDefects ? 'fail' : 'pass') + '">';
            html += '<td>' + (i + 1) + '</td>';
            html += '<td>' + m.fileName + '</td>';
            html += '<td>' + m.className + '</td>';
            html += '<td>' + (m.confidence * 100).toFixed(1) + '%</td>';
            html += '<td>' + m.inferenceMs.toFixed(0) + ' ms</td>';
            html += '<td>' + (m.defectCount || 0) + '</td>';
        } else {
            const pass = m.confidence >= (appConfig.confidenceThreshold || 0.5);
            html += '<tr class="' + (pass ? 'pass' : 'fail') + '">';
            html += '<td>' + (i + 1) + '</td>';
            html += '<td>' + m.fileName + '</td>';
            html += '<td>' + m.className + '</td>';
            html += '<td>' + (m.confidence * 100).toFixed(1) + '%</td>';
            html += '<td>' + m.inferenceMs.toFixed(0) + ' ms</td>';
            html += '<td>' + (pass ? 'YES' : 'NO') + '</td>';
        }
        html += '</tr>';
    }

    // Summary row
    const avgMs = metricsLog.reduce((s, m) => s + m.inferenceMs, 0) / metricsLog.length;
    if (isMultiLabel) {
        const totalDefects = metricsLog.reduce((s, m) => s + (m.defectCount || 0), 0);
        const cleanCount = metricsLog.filter(m => (m.defectCount || 0) === 0).length;
        html += '<tr class="summary"><td colspan="3">Total: ' + metricsLog.length + '</td>';
        html += '<td>Clean: ' + cleanCount + '/' + metricsLog.length + '</td>';
        html += '<td>Avg: ' + avgMs.toFixed(0) + ' ms</td>';
        html += '<td>' + totalDefects + ' total</td></tr>';
    } else {
        const passCount = metricsLog.filter(m => m.confidence >= (appConfig.confidenceThreshold || 0.5)).length;
        html += '<tr class="summary"><td colspan="3">Total: ' + metricsLog.length + '</td>';
        html += '<td>Pass: ' + passCount + '/' + metricsLog.length + '</td>';
        html += '<td>Avg: ' + avgMs.toFixed(0) + ' ms</td>';
        html += '<td>' + (passCount / metricsLog.length * 100).toFixed(0) + '%</td></tr>';
    }
    html += '</table>';
    el.innerHTML = html;
}

// ---- Single Image Handler -----------------------------------

async function handleSingleRun() {
    if (!model || !appConfig) return;

    const file = $('imageInput').files[0];
    if (!file) {
        setStatus('Select an image first.', 'error');
        return;
    }

    $('runButton').disabled = true;
    setStatus('Running inference...', 'loading');

    const canvas = $('resultCanvas');
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    canvas.style.display = 'none';

    const img = new Image();
    img.src = URL.createObjectURL(file);

    img.onload = async () => {
        try {
            const output = await runInference(img);
            const interpreted = interpretResults(output, img.naturalWidth, img.naturalHeight);

            drawResult(canvas, img, interpreted);
            renderClassScores(interpreted.classification ? interpreted.classification.allScores : null);
            renderRawOutput(output);

            const cls = interpreted.classification || {};
            showResultBanner(cls, appConfig.confidenceThreshold || 0.5);
            const ml = interpreted.multiLabel;
            logMetric({
                fileName: file.name,
                className: cls.className || '—',
                confidence: cls.confidence || 0,
                inferenceMs: output.inferenceMs,
                defectCount: ml ? ml.defectCount : undefined
            });

            if (ml) {
                if (ml.defectCount > 0) {
                    setStatus('Defects found: ' + ml.detectedDefects.map(d => d.className).join(', ') + ' — ' + output.inferenceMs.toFixed(0) + 'ms', 'warn');
                } else {
                    setStatus('No defects detected — ' + output.inferenceMs.toFixed(0) + 'ms', 'ready');
                }
            } else if (cls.confidence >= (appConfig.confidenceThreshold || 0.5)) {
                setStatus('Detected: ' + cls.className + ' (' + (cls.confidence * 100).toFixed(1) + '%) in ' + output.inferenceMs.toFixed(0) + 'ms', 'ready');
            } else {
                setStatus('No detection above threshold (' + (appConfig.confidenceThreshold * 100) + '%) — ' + output.inferenceMs.toFixed(0) + 'ms', 'warn');
            }
        } catch (err) {
            setStatus('Inference error: ' + err.message, 'error');
            console.error(err);
        } finally {
            $('runButton').disabled = false;
            URL.revokeObjectURL(img.src);
        }
    };

    img.onerror = () => {
        setStatus('Could not load image file.', 'error');
        $('runButton').disabled = false;
    };
}

// ---- Batch Handler ------------------------------------------

async function handleBatchRun() {
    if (!model || !appConfig) return;

    const files = $('batchInput').files;
    if (!files || files.length === 0) {
        setStatus('Select image(s) for batch testing.', 'error');
        return;
    }

    $('batchButton').disabled = true;
    $('runButton').disabled = true;
    clearMetrics();

    const total = files.length;
    for (let i = 0; i < total; i++) {
        setStatus('Batch: processing ' + (i + 1) + '/' + total + ' — ' + files[i].name, 'loading');

        const result = await processOneFile(files[i]);
        if (result) {
            logMetric(result);
        }
    }

    setStatus('Batch complete: ' + total + ' images processed.', 'ready');
    $('batchButton').disabled = false;
    $('runButton').disabled = false;
}

function processOneFile(file) {
    return new Promise((resolve) => {
        const img = new Image();
        img.src = URL.createObjectURL(file);

        img.onload = async () => {
            try {
                const output = await runInference(img);
                const interpreted = interpretResults(output, img.naturalWidth, img.naturalHeight);
                const cls = interpreted.classification || {};
                const ml = interpreted.multiLabel;

                resolve({
                    fileName: file.name,
                    className: cls.className || '—',
                    confidence: cls.confidence || 0,
                    inferenceMs: output.inferenceMs,
                    defectCount: ml ? ml.defectCount : undefined
                });
            } catch (err) {
                console.error('Error processing ' + file.name, err);
                resolve({
                    fileName: file.name,
                    className: 'ERROR',
                    confidence: 0,
                    inferenceMs: 0
                });
            } finally {
                URL.revokeObjectURL(img.src);
            }
        };

        img.onerror = () => {
            URL.revokeObjectURL(img.src);
            resolve({
                fileName: file.name,
                className: 'LOAD ERROR',
                confidence: 0,
                inferenceMs: 0
            });
        };
    });
}

// ---- Init ---------------------------------------------------

async function initApp() {
    // Populate model dropdown from registry
    populateModelSelector();

    // Wire up model selector
    const sel = $('modelSelector');
    if (sel) {
        sel.onchange = async () => {
            clearMetrics();
            await switchModel(sel.value);
        };
    }

    // Wire up buttons
    $('runButton').onclick = handleSingleRun;
    $('batchButton').onclick = handleBatchRun;
    $('clearMetrics').onclick = () => { clearMetrics(); };

    // Single image preview
    $('imageInput').onchange = (evt) => {
        const file = evt.target.files[0];
        const preview = $('preview');
        if (file) {
            preview.src = URL.createObjectURL(file);
            preview.style.display = 'block';
            if (model) {
                $('runButton').disabled = false;
                setStatus('Image selected. Press Run.', 'ready');
            }
        } else {
            preview.style.display = 'none';
        }
        resetResultPanels();
    };

    // Load the default model
    if (sel && sel.value) {
        await switchModel(sel.value);
    } else {
        setStatus('No models found in registry.', 'error');
    }
}
