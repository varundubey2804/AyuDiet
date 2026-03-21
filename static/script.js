// API Configuration & DOM Elements
const API_URL = '/api/consult';
const consultBtn = document.getElementById('consult-btn');
const queryInput = document.getElementById('query-input');
const loadingDiv = document.getElementById('loading');
const resultsDiv = document.getElementById('results');

// Output DOM Elements
const doshaResult = document.getElementById('dosha-result');
const dietResult = document.getElementById('diet-result');
const adviceResult = document.getElementById('advice-result');

// API Call Logic
consultBtn.addEventListener('click', async () => {
    const query = queryInput.value.trim();

    if (!query) {
        alert('Please enter your symptoms or query first.');
        return;
    }

    // UI State: Loading
    consultBtn.disabled = true;
    loadingDiv.classList.remove('hidden');
    resultsDiv.classList.add('hidden');

    try {
        const response = await fetch(API_URL, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ query })
        });

        if (!response.ok) {
            throw new Error(`Server error: ${response.status}`);
        }

        const data = await response.json();

        if (data.error) {
            throw new Error(data.error);
        }

        // Update UI with Data
        updateConsultationUI(data);

    } catch (error) {
        console.error('Error fetching consultation:', error);
        alert('Failed to get consultation. Please try again later.');
    } finally {
        // UI State: Restore
        consultBtn.disabled = false;
        loadingDiv.classList.add('hidden');
    }
});

function updateConsultationUI(data) {
    // 1. Dosha
    doshaResult.textContent = data.dosha || "Unknown";

    // 2. Recommended Diet
    dietResult.innerHTML = '';
    if (data.foods && Array.isArray(data.foods)) {
        data.foods.forEach(food => {
            const li = document.createElement('li');
            li.innerHTML = `<strong>${food.TranslatedRecipeName || 'Unknown Food'}</strong>
                            <span class="text-xs text-gray-500">(${food.Diet || 'N/A'})</span>`;
            dietResult.appendChild(li);
        });
    } else {
        dietResult.innerHTML = "<li>No specific food recommendations available.</li>";
    }

    // 3. Advice & Itinerary
    if (data.advice) {
        // Simple markdown parsing to HTML if needed, or just insert as innerText
        // For simplicity, using textContent and CSS white-space: pre-line handles newlines.
        adviceResult.textContent = data.advice;
    } else {
        adviceResult.textContent = "No advice generated.";
    }

    // Show Results
    resultsDiv.classList.remove('hidden');
    resultsDiv.classList.add('fade-in');
}

// MediaPipe Setup
const videoElement = document.getElementById('input_video');
const canvasElement = document.getElementById('output_canvas');
const canvasCtx = canvasElement.getContext('2d');
const formFeedback = document.getElementById('form-feedback');

// Initialize Pose Model
const pose = new window.Pose({
    locateFile: (file) => {
        return `https://cdn.jsdelivr.net/npm/@mediapipe/pose/${file}`;
    }
});

pose.setOptions({
    modelComplexity: 1,
    smoothLandmarks: true,
    enableSegmentation: false,
    smoothSegmentation: false,
    minDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5
});

pose.onResults(onResults);

// Start Camera
const camera = new window.Camera(videoElement, {
    onFrame: async () => {
        await pose.send({ image: videoElement });
    },
    width: 640,
    height: 480
});

// Trigger Camera Start when DOM is ready
document.addEventListener("DOMContentLoaded", () => {
    camera.start();
    formFeedback.textContent = "Camera starting...";
});

// MediaPipe Results Callback
function onResults(results) {
    // Canvas sizing based on video aspect ratio
    canvasElement.width = videoElement.videoWidth;
    canvasElement.height = videoElement.videoHeight;

    // Clear canvas
    canvasCtx.save();
    canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);

    // Draw original video
    canvasCtx.drawImage(
        results.image, 0, 0, canvasElement.width, canvasElement.height);

    // Draw keypoints and skeleton if pose detected
    if (results.poseLandmarks) {
        window.drawConnectors(canvasCtx, results.poseLandmarks, window.POSE_CONNECTIONS,
                       {color: '#00FF00', lineWidth: 4});
        window.drawLandmarks(canvasCtx, results.poseLandmarks,
                      {color: '#FF0000', lineWidth: 2});

        trackExercise(results.poseLandmarks);
    } else {
        formFeedback.textContent = "No pose detected. Ensure full body visibility.";
        formFeedback.className = "mb-2 text-center font-bold text-lg text-red-500 py-2 rounded bg-red-100";
    }

    canvasCtx.restore();
}

// Exercise Tracking Logic
let repCount = 0;
let stage = 'up'; // Current phase of the exercise
const repCountElement = document.getElementById('rep-count');
const exerciseTypeSelector = document.getElementById('exercise-type');

function calculateAngle(a, b, c) {
    // a, b, c are objects with x and y coordinates from landmarks
    // e.g. a=hip, b=knee, c=ankle
    const radians = Math.atan2(c.y - b.y, c.x - b.x) - Math.atan2(a.y - b.y, a.x - b.x);
    let angle = Math.abs(radians * 180.0 / Math.PI);

    if (angle > 180.0) {
        angle = 360 - angle;
    }
    return angle;
}

function updateFeedbackUI(msg, status) {
    formFeedback.textContent = msg;
    if (status === 'success') {
        formFeedback.className = "mb-2 text-center font-bold text-lg text-green-600 py-2 rounded bg-green-100";
    } else if (status === 'warning') {
        formFeedback.className = "mb-2 text-center font-bold text-lg text-orange-500 py-2 rounded bg-orange-100";
    } else {
        formFeedback.className = "mb-2 text-center font-bold text-lg text-gray-700 py-2 rounded bg-gray-100";
    }
}

function trackExercise(landmarks) {
    const exercise = exerciseTypeSelector.value;

    if (exercise === 'squats') {
        // Find Hip, Knee, Ankle for Squats (Left Side)
        // Mapping based on MediaPipe Pose (11, 13, 15 arm / 23, 25, 27 leg)
        // Left: Hip=23, Knee=25, Ankle=27
        const hip = landmarks[23];
        const knee = landmarks[25];
        const ankle = landmarks[27];

        if (hip && knee && ankle) {
            const angle = calculateAngle(hip, knee, ankle);

            if (angle > 160) {
                if (stage === 'down') {
                    repCount++;
                    repCountElement.textContent = repCount;
                    updateFeedbackUI("Good Rep!", "success");
                }
                stage = 'up';
            } else if (angle < 90) {
                stage = 'down';
                updateFeedbackUI("Good Depth - Push Up!", "success");
            } else if (stage === 'down' && angle > 90 && angle <= 160) {
                 updateFeedbackUI("Go lower...", "warning");
            } else if (stage === 'up' && angle <= 160 && angle >= 90) {
                 updateFeedbackUI("Going down...", "success");
            }

            // Draw angle on canvas for debug/visuals
            canvasCtx.fillStyle = 'red';
            canvasCtx.font = '24px Arial';
            // Translate normalized coordinates to canvas space
            canvasCtx.fillText(Math.round(angle).toString(), knee.x * canvasElement.width, knee.y * canvasElement.height - 20);
        } else {
             updateFeedbackUI("Legs not fully visible", "warning");
        }
    }
}
