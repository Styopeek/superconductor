document.addEventListener('DOMContentLoaded', function () {
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const loading = document.querySelector('.loading');
    const results = document.getElementById('results');

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.style.borderColor = '#2ecc71';
    });

    dropZone.addEventListener('dragleave', (e) => {
        e.preventDefault();
        dropZone.style.borderColor = '#3498db';
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.style.borderColor = '#3498db';
        const files = e.dataTransfer.files;
        if (files.length > 0) handleFile(files[0]);
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) handleFile(e.target.files[0]);
    });

    function handleFile(file) {
        if (!file.type.startsWith('image/')) {
            alert('Загрузите файл изображения');
            return;
        }

        const reader = new FileReader();
        reader.onload = function (e) {
            const img = document.createElement('img');
            img.src = e.target.result;
            dropZone.innerHTML = '';
            dropZone.appendChild(img);
            loading.style.display = 'flex';
            results.style.display = 'none';
        };
        reader.readAsDataURL(file);
        analyzePhaseDiagram(file);
    }

    function analyzePhaseDiagram(file) {
        const data = new FormData();
        data.append('file', file);

        fetch('/calculate-parameters', { method: 'POST', body: data })
            .then(response => response.json())
            .then(value => {
                if (!value.params) throw new Error(value.detail || 'Некорректный ответ сервера');
                updateResults(value.params);
                loading.style.display = 'none';
                results.style.display = 'block';
            })
            .catch(error => {
                loading.style.display = 'none';
                alert('Ошибка расчета: ' + error.message);
            });
    }

    function updateResults(parameters) {
        animateProgress('D_bar', 100, 'D_value', Number(parameters.D).toFixed(6));
        animateProgress('V_bar', 100, 'V_value', Number(parameters.V).toFixed(6));
        animateProgress('tb_bar', 100, 'tb_value', Number(parameters.tb).toFixed(6));
        animateProgress('tp_bar', 100, 'tp_value', Number(parameters.tp).toFixed(6));
    }

    function animateProgress(progressId, percentage, valueId, finalValue) {
        const progress = document.getElementById(progressId);
        const value = document.getElementById(valueId);
        let current = 0;
        const interval = setInterval(() => {
            if (current >= percentage) {
                clearInterval(interval);
                value.textContent = finalValue;
            } else {
                current += 1;
                progress.style.width = current + '%';
            }
        }, 5);
    }
});
