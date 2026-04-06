function uploadImage() {
  const input = document.getElementById("imageInput");
  const file = input.files[0];

  if (!file) {
    document.getElementById("result").innerText = "Please select an image.";
    return;
  }

  const formData = new FormData();
  formData.append("image", file);

  // Show preview
  const preview = document.getElementById("preview");
  preview.src = URL.createObjectURL(file);
  preview.style.display = "block";

  const resultDiv = document.getElementById("result");
  resultDiv.innerHTML = '<span style="color:#888;">Predicting...</span>';

  fetch("http://127.0.0.1:5000/predict", {
    method: "POST",
    body: formData
  })
    .then(res => res.json())
    .then(data => {
      resultDiv.innerHTML = `<span style="color:#007aff;">Prediction: <b>${data.prediction.charAt(0).toUpperCase() + data.prediction.slice(1)}</b></span>`;
    })
    .catch(() => {
      resultDiv.innerHTML = '<span style="color:#e74c3c;">Prediction failed. Please try again.</span>';
    });
}