document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const previewContainer = document.getElementById('previewContainer');
    const previewImage = document.getElementById('previewImage');
    const resultsSection = document.getElementById('resultsSection');
    const loading = document.getElementById('loading');
    const errorMessage = document.getElementById('errorMessage');
    const predictionClass = document.getElementById('predictionClass');
    const predictionConfidence = document.getElementById('predictionConfidence');
    const probabilitiesList = document.getElementById('probabilitiesList');
    const gradcamCard = document.getElementById('gradcamCard');
    const gradcamImage = document.getElementById('gradcamImage');

    // click to upload
    dropZone.addEventListener('click', () => fileInput.click());

    // file input change
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    // drag and drop events
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('drag-over');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('drag-over');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('drag-over');

        if (e.dataTransfer.files.length > 0) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    function handleFile(file) {
        // validate file type
        if (!file.type.startsWith('image/')) {
            showError('Please upload an image file');
            return;
        }

        // show preview
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
            previewContainer.classList.add('visible');
        };
        reader.readAsDataURL(file);

        // send to server
        uploadAndPredict(file);
    }

    async function uploadAndPredict(file) {
        // reset UI
        hideError();
        resultsSection.classList.remove('visible');
        loading.classList.add('visible');

        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (data.success) {
                displayResults(data);
            } else {
                showError(data.error || 'Prediction failed');
            }
        } catch (error) {
            showError('Network error: ' + error.message);
        } finally {
            loading.classList.remove('visible');
        }
    }

    function displayResults(data) {
        // show prediction
        predictionClass.textContent = data.prediction;
        predictionConfidence.textContent = `${data.confidence}% confidence`;

        // show probabilities
        probabilitiesList.innerHTML = '';
        const sortedProbs = Object.entries(data.probabilities)
            .sort((a, b) => b[1] - a[1]);

        for (const [className, prob] of sortedProbs) {
            const item = document.createElement('div');
            item.className = 'prob-item';
            item.innerHTML = `
                <span class="prob-label">${className}</span>
                <div class="prob-bar-container">
                    <div class="prob-bar" style="width: ${prob}%"></div>
                </div>
                <span class="prob-value">${prob}%</span>
            `;
            probabilitiesList.appendChild(item);
        }

        // show grad-cam if available
        if (data.gradcam) {
            gradcamImage.src = 'data:image/png;base64,' + data.gradcam;
            gradcamCard.style.display = 'block';
        } else {
            gradcamCard.style.display = 'none';
        }

        resultsSection.classList.add('visible');
    }

    function showError(message) {
        errorMessage.textContent = message;
        errorMessage.classList.add('visible');
    }

    function hideError() {
        errorMessage.classList.remove('visible');
    }
});
