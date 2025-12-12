let currentSessionId = null;
let currentFile = null;
let resultImages = [];
let currentImageIndex = 0;
let pollInterval = null;

const uploadSection = document.getElementById('upload-section');
const progressSection = document.getElementById('progress-section');
const resultsSection = document.getElementById('results-section');
const errorSection = document.getElementById('error-section');

const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const greenScreenCheckbox = document.getElementById('green-screen-checkbox');
const fileInfo = document.getElementById('file-info');
const previewImage = document.getElementById('preview-image');
const fileName = document.getElementById('file-name');
const fileSize = document.getElementById('file-size');
const solveBtn = document.getElementById('solve-btn');

const progressFill = document.getElementById('progress-fill');
const progressText = document.getElementById('progress-text');
const statusText = document.getElementById('status-text');
const sessionIdSpan = document.getElementById('session-id');
const logsOutput = document.getElementById('logs-output');

const resultImage = document.getElementById('result-image');
const imageCounter = document.getElementById('image-counter');
const prevBtn = document.getElementById('prev-btn');
const nextBtn = document.getElementById('next-btn');
const imageLabelText = document.getElementById('image-label-text');
const processingTime = document.getElementById('processing-time');
const downloadBtn = document.getElementById('download-btn');
const downloadJsonBtn = document.getElementById('download-json-btn');
const newPuzzleBtn = document.getElementById('new-puzzle-btn');

const errorMessage = document.getElementById('error-message');
const retryBtn = document.getElementById('retry-btn');

document.addEventListener('DOMContentLoaded', () => {
    setupEventListeners();
});

function setupEventListeners() {
    fileInput.addEventListener('change', handleFileSelect);
    
    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('dragover', handleDragOver);
    dropZone.addEventListener('dragleave', handleDragLeave);
    dropZone.addEventListener('drop', handleDrop);
    
    document.querySelectorAll('.sample-btn').forEach(btn => {
        btn.addEventListener('click', () => loadSampleImage(btn.dataset.sample));
    });
    
    solveBtn.addEventListener('click', startSolving);

    prevBtn.addEventListener('click', showPreviousImage);
    nextBtn.addEventListener('click', showNextImage);
    
    downloadBtn.addEventListener('click', downloadResult);
    downloadJsonBtn.addEventListener('click', downloadRobotJson);
    newPuzzleBtn.addEventListener('click', resetApp);
    retryBtn.addEventListener('click', resetApp);
}

function handleFileSelect(event) {
    const file = event.target.files[0];
    if (file) {
        processFile(file);
    }
}

function handleDragOver(event) {
    event.preventDefault();
    dropZone.classList.add('drag-over');
}

function handleDragLeave(event) {
    event.preventDefault();
    dropZone.classList.remove('drag-over');
}

function handleDrop(event) {
    event.preventDefault();
    dropZone.classList.remove('drag-over');
    
    const file = event.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        processFile(file);
    } else {
        showError('Please drop a valid image file');
    }
}

function processFile(file) {
    currentFile = file;

    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        fileName.textContent = file.name;
        fileSize.textContent = formatFileSize(file.size);
        fileInfo.style.display = 'block';
    };
    reader.readAsDataURL(file);
}

async function loadSampleImage(sampleName) {
    try {
        const response = await fetch(`/api/sample/${sampleName}`);
        const blob = await response.blob();
        const file = new File([blob], sampleName, { type: blob.type });
        processFile(file);
    } catch (error) {
        showError('Failed to load sample image: ' + error.message);
    }
}

function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(2) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
}

async function startSolving() {
    if (!currentFile) return;

    const formData = new FormData();
    formData.append('file', currentFile);
    formData.append('green_screen', greenScreenCheckbox.checked);
    
    try {
        const response = await fetch('/api/upload', {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            throw new Error('Failed to upload file');
        }
        
        const data = await response.json();
        currentSessionId = data.session_id;

        showSection('progress');
        sessionIdSpan.textContent = currentSessionId;
        
        startStatusPolling();
        
    } catch (error) {
        showError('Failed to start puzzle solving: ' + error.message);
    }
}

function startStatusPolling() {
    if (pollInterval) {
        clearInterval(pollInterval);
    }
    
    pollInterval = setInterval(async () => {
        await updateStatus();
    }, 1000); 
    
    updateStatus();
}

function stopStatusPolling() {
    if (pollInterval) {
        clearInterval(pollInterval);
        pollInterval = null;
    }
}

async function updateStatus() {
    if (!currentSessionId) return;
    
    try {
        const response = await fetch(`/api/status/${currentSessionId}`);
        
        if (!response.ok) {
            throw new Error('Failed to get status');
        }
        
        const data = await response.json();
        
        progressFill.style.width = data.progress + '%';
        progressText.textContent = data.progress + '%';
        
        statusText.textContent = data.status.charAt(0).toUpperCase() + data.status.slice(1);
        
        if (data.logs && data.logs.length > 0) {
            logsOutput.innerHTML = data.logs.map(log => 
                `<div>${escapeHtml(log)}</div>`
            ).join('');
            logsOutput.scrollTop = logsOutput.scrollHeight;
        }

        if (data.status === 'completed') {
            stopStatusPolling();
            showResults(data);
        } else if (data.status === 'error') {
            stopStatusPolling();
            showError(data.error || 'An unknown error occurred');
        }
        
    } catch (error) {
        console.error('Status update error:', error);
    }
}

function showResults(data) {
    resultImages = data.images || [];
    currentImageIndex = resultImages.length - 1;
    
    if (resultImages.length === 0) {
        showError('No result images found');
        return;
    }

    if (data.start_time && data.end_time) {
        const start = new Date(data.start_time);
        const end = new Date(data.end_time);
        const seconds = ((end - start) / 1000).toFixed(2);
        processingTime.textContent = seconds + ' seconds';
    }

    showSection('results');
    updateImageDisplay();
}

function updateImageDisplay() {
    if (resultImages.length === 0) return;
 
    resultImage.src = resultImages[currentImageIndex];

    imageCounter.textContent = `${currentImageIndex + 1} / ${resultImages.length}`;
    
    if (currentImageIndex === resultImages.length - 1) {
        imageLabelText.textContent = 'Final Result';
    } else {
        imageLabelText.textContent = `Step ${currentImageIndex + 1}`;
    }
    
    prevBtn.disabled = currentImageIndex === 0;
    nextBtn.disabled = currentImageIndex === resultImages.length - 1;
}

function showPreviousImage() {
    if (currentImageIndex > 0) {
        currentImageIndex--;
        updateImageDisplay();
    }
}

function showNextImage() {
    if (currentImageIndex < resultImages.length - 1) {
        currentImageIndex++;
        updateImageDisplay();
    }
}

function downloadResult() {
    if (resultImages.length === 0) return;
    
    const link = document.createElement('a');
    link.href = resultImages[currentImageIndex];
    link.download = `puzzlesolver_result_${currentImageIndex + 1}.png`;
    link.click();
}

async function downloadRobotJson() {
    if (!currentSessionId) return;
    
    try {
        const response = await fetch(`/api/robot-json/${currentSessionId}`);
        if (!response.ok) {
            throw new Error('Failed to generate robot JSON');
        }
        
        const data = await response.json();
        const jsonStr = JSON.stringify(data, null, 2);
        const blob = new Blob([jsonStr], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        
        const link = document.createElement('a');
        link.href = url;
        link.download = `puzzlesolver_robot_${currentSessionId}.json`;
        link.click();
        
        URL.revokeObjectURL(url);
    } catch (error) {
        alert('Failed to download robot JSON: ' + error.message);
    }
}   link.click();

function showSection(section) {
    uploadSection.style.display = 'none';
    progressSection.style.display = 'none';
    resultsSection.style.display = 'none';
    errorSection.style.display = 'none';
    
    switch (section) {
        case 'upload':
            uploadSection.style.display = 'block';
            break;
        case 'progress':
            progressSection.style.display = 'block';
            break;
        case 'results':
            resultsSection.style.display = 'block';
            break;
        case 'error':
            errorSection.style.display = 'block';
            break;
    }
}

function showError(message) {
    errorMessage.textContent = message;
    showSection('error');
    stopStatusPolling();
}

function resetApp() {
    currentSessionId = null;
    currentFile = null;
    resultImages = [];
    currentImageIndex = 0;
    
    fileInfo.style.display = 'none';
    fileInput.value = '';
    greenScreenCheckbox.checked = false;
    logsOutput.innerHTML = '';
    progressFill.style.width = '0%';
    progressText.textContent = '0%';
    
    showSection('upload');
    stopStatusPolling();
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

document.addEventListener('keydown', (event) => {
    if (resultsSection.style.display !== 'none') {
        if (event.key === 'ArrowLeft') {
            showPreviousImage();
        } else if (event.key === 'ArrowRight') {
            showNextImage();
        }
    }
});
