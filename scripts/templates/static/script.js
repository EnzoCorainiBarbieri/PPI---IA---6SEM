document.addEventListener('DOMContentLoaded', function() {
    const toggleBtn = document.getElementById('toggle-processing');
    const refreshBtn = document.getElementById('refresh-camera');
    const statusValue = document.getElementById('processing-value');
    const statusText = document.getElementById('status-text');
    const videoFeed = document.getElementById('video-feed');

    // Atualizar status do processamento
    function updateStatus() {
        fetch('/status')
            .then(response => response.json())
            .then(data => {
                statusValue.textContent = data.processing_enabled ? 'Ligado' : 'Desligado';
                statusText.textContent = data.processing_enabled ? 
                    'Processando microexpressões...' : 'Processamento pausado';
                
                if (data.processing_enabled) {
                    statusText.style.color = '#00b894';
                    toggleBtn.innerHTML = '⏸️ Pausar Processamento';
                } else {
                    statusText.style.color = '#ff7675';
                    toggleBtn.innerHTML = '▶️ Retomar Processamento';
                }
            })
            .catch(error => {
                console.error('Erro ao atualizar status:', error);
            });
    }

    // Alternar processamento
    toggleBtn.addEventListener('click', function() {
        fetch('/toggle_processing')
            .then(response => response.json())
            .then(data => {
                updateStatus();
            })
            .catch(error => {
                console.error('Erro ao alternar processamento:', error);
            });
    });

    // Recarregar câmera
    refreshBtn.addEventListener('click', function() {
        videoFeed.classList.add('loading');
        
        // Força recarregamento do vídeo
        const src = videoFeed.src;
        videoFeed.src = '';
        setTimeout(() => {
            videoFeed.src = src;
            videoFeed.classList.remove('loading');
        }, 100);
    });

    // Atualizar status a cada 3 segundos
    setInterval(updateStatus, 3000);

    // Atualizar status inicial
    updateStatus();
});