// File Upload Display
document.getElementById('csv-file')?.addEventListener('change', function(e) {
    const fileName = e.target.files[0]?.name || 'No file chosen';
    document.getElementById('file-name').textContent = fileName;
});

// Single Prediction Form
document.getElementById('prediction-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    
    const formData = new FormData(e.target);
    const submitButton = e.target.querySelector('button[type="submit"]');
    const originalText = submitButton.textContent;
    
    // Show loading state
    submitButton.disabled = true;
    submitButton.innerHTML = '<span class="loading"></span> Predicting...';
    
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (result.success) {
            displayResults(result);
            document.getElementById('results').style.display = 'block';
            document.getElementById('results').scrollIntoView({ behavior: 'smooth' });
        } else {
            alert('Error: ' + result.error);
        }
    } catch (error) {
        alert('Error connecting to server: ' + error.message);
    } finally {
        submitButton.disabled = false;
        submitButton.textContent = originalText;
    }
});

// Display Single Prediction Results
function displayResults(result) {
    // Set prediction result
    const predictionElement = document.getElementById('prediction-result');
    predictionElement.textContent = result.prediction;
    predictionElement.className = `prediction-${result.prediction.toLowerCase()}`;
    
    // Set probabilities
    const probabilities = result.probabilities;
    
    // High Performance
    const highBar = document.getElementById('prob-high');
    const highText = document.getElementById('prob-high-text');
    highBar.style.width = probabilities.High + '%';
    highText.textContent = probabilities.High.toFixed(2) + '%';
    
    // Medium Performance
    const mediumBar = document.getElementById('prob-medium');
    const mediumText = document.getElementById('prob-medium-text');
    mediumBar.style.width = probabilities.Medium + '%';
    mediumText.textContent = probabilities.Medium.toFixed(2) + '%';
    
    // Low Performance
    const lowBar = document.getElementById('prob-low');
    const lowText = document.getElementById('prob-low-text');
    lowBar.style.width = probabilities.Low + '%';
    lowText.textContent = probabilities.Low.toFixed(2) + '%';
    
    // Set SHAP plot
    const shapPlot = document.getElementById('shap-plot');
    shapPlot.src = 'data:image/png;base64,' + result.shap_plot;
}

// Form validation helpers
document.querySelectorAll('input[type="number"]').forEach(input => {
    input.addEventListener('input', function() {
        const min = parseFloat(this.min);
        const max = parseFloat(this.max);
        const value = parseFloat(this.value);
        
        if (value < min) this.value = min;
        if (value > max) this.value = max;
    });
});

// Auto-calculate Parental Involvement Numeric based on selection
document.getElementById('parental_involvement')?.addEventListener('change', function() {
    const mapping = {
        'Very involved': 4,
        'Moderately involved': 3,
        'Somewhat involved': 2,
        'Not very involved': 1,
        'Not involved at all': 0
    };
    const numericInput = document.getElementById('Parental_involvement_num');
    if (numericInput) {
        numericInput.value = mapping[this.value] || 2;
    }
});

// Initialize tooltips
document.addEventListener('DOMContentLoaded', function() {
    // Add any initialization code here
    console.log('Student Performance Prediction System initialized');
});
