let currentResults = null;

// File input handling
const fileInput = document.getElementById('fileInput');
const uploadBox = document.getElementById('uploadBox');
const fileName = document.getElementById('fileName');

fileInput.addEventListener('change', handleFileSelect);

// Drag and drop
uploadBox.addEventListener('click', () => fileInput.click());

uploadBox.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadBox.classList.add('dragover');
});

uploadBox.addEventListener('dragleave', () => {
    uploadBox.classList.remove('dragover');
});

uploadBox.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadBox.classList.remove('dragover');
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        fileInput.files = files;
        handleFileSelect();
    }
});

function handleFileSelect() {
    const file = fileInput.files[0];
    if (!file) return;
    
    fileName.textContent = `Selected: ${file.name} (${formatFileSize(file.size)})`;
    uploadFile(file);
}

function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

async function uploadFile(file) {
    // Hide previous results and errors
    document.getElementById('results').style.display = 'none';
    document.getElementById('error').style.display = 'none';
    
    // Show loading
    document.getElementById('loading').style.display = 'block';
    
    const formData = new FormData();
    formData.append('file', file);
    
    try {
        const response = await fetch('/upload', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        // Hide loading
        document.getElementById('loading').style.display = 'none';
        
        if (data.success) {
            currentResults = data.results;
            displayResults(data.results);
        } else {
            showError(data.error || 'An error occurred while processing the audio');
        }
    } catch (error) {
        document.getElementById('loading').style.display = 'none';
        showError('Failed to upload file: ' + error.message);
    }
}

function showError(message) {
    const errorDiv = document.getElementById('error');
    errorDiv.textContent = '❌ Error: ' + message;
    errorDiv.style.display = 'block';
}

function displayResults(results) {
    // Show results section
    document.getElementById('results').style.display = 'block';
    
    // Update summary cards
    document.getElementById('duration').textContent = results.audio_info.duration_seconds.toFixed(1) + 's';
    document.getElementById('musicSegments').textContent = results.summary.music_segments;
    document.getElementById('speechSegments').textContent = results.summary.speech_segments;
    document.getElementById('mixedSegments').textContent = results.summary.mixed_segments || 0;
    
    // Display segments
    const segmentsContainer = document.getElementById('segmentsContainer');
    segmentsContainer.innerHTML = '<h3>🎯 Segments</h3>';
    
    results.segments.forEach(segment => {
        const segmentDiv = document.createElement('div');
        segmentDiv.className = `segment ${segment.type}`;
        
        let content = `
            <div class="segment-header">
                <div class="segment-type">
                    ${segment.type === 'music' ? '🎵' : segment.type === 'speech' ? '🗣️' : '🎭'} 
                    ${segment.type.charAt(0).toUpperCase() + segment.type.slice(1)} Segment #${segment.segment_id}
                </div>
                <div class="segment-time">
                    ${segment.start_time.toFixed(2)}s - ${segment.end_time.toFixed(2)}s 
                    (${segment.duration.toFixed(2)}s)
                </div>
            </div>
        `;
        
        if ((segment.type === 'music' || segment.type === 'mixed') && segment.instruments) {
            content += '<div class="instruments">';
            segment.instruments.forEach(inst => {
                content += `
                    <div class="instrument-tag">
                        ${inst.instrument}: ${(inst.confidence * 100).toFixed(1)}%
                    </div>
                `;
            });
            content += '</div>';
        }
        
        if ((segment.type === 'speech' || segment.type === 'mixed') && segment.transcription) {
            const text = segment.transcription.text || '(No speech detected)';
            content += `
                <div class="transcription">
                    💬 "${text}"
                </div>
            `;
        }
        
        segmentDiv.innerHTML = content;
        segmentsContainer.appendChild(segmentDiv);
    });
    
    // Display visualizations
    if (results.visualizations) {
        const vizSection = document.getElementById('visualizationsSection');
        vizSection.style.display = 'block';
        
        if (results.visualizations.timeline) {
            document.getElementById('vizTimeline').src = results.visualizations.timeline;
        }
        if (results.visualizations.distribution) {
            document.getElementById('vizDistribution').src = results.visualizations.distribution;
        }
        if (results.visualizations.waveform) {
            document.getElementById('vizWaveform').src = results.visualizations.waveform;
        }
        if (results.visualizations.spectrogram) {
            document.getElementById('vizSpectrogram').src = results.visualizations.spectrogram;
        }
        if (results.visualizations.instruments) {
            document.getElementById('vizInstruments').src = results.visualizations.instruments;
        }
    }
    
    // Display JSON
    document.getElementById('jsonOutput').textContent = JSON.stringify(results, null, 2);
    
    // Scroll to results
    document.getElementById('results').scrollIntoView({ behavior: 'smooth' });
}

function downloadJSON() {
    if (!currentResults) return;
    
    const dataStr = JSON.stringify(currentResults, null, 2);
    const dataBlob = new Blob([dataStr], { type: 'application/json' });
    const url = URL.createObjectURL(dataBlob);
    
    const link = document.createElement('a');
    link.href = url;
    link.download = 'audio_analysis_results.json';
    link.click();
    
    URL.revokeObjectURL(url);
}
