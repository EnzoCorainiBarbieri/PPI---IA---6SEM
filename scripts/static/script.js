// static/script.js
class MicroExpressionUI {
    constructor() {
        this.init();
    }

    init() {
        this.bindEvents();
        this.updateVideoStatus();
    }

    bindEvents() {
        const videoFeed = document.getElementById('video-feed');
        
        videoFeed.onload = () => {
            this.updateStatus('SISTEMA ATIVO - TRANSMITINDO', 'success');
            videoFeed.classList.remove('loading');
        };

        videoFeed.onerror = () => {
            this.updateStatus('ERRO NA TRANSMISSÃO', 'error');
        };
    }

    updateStatus(message, type = 'info') {
        const statusElement = document.getElementById('status-text');
        const statusIndicator = document.querySelector('.status-indicator');
        
        statusElement.textContent = message;
        
        // Reset classes
        statusIndicator.className = 'status-indicator';
        
        switch(type) {
            case 'success':
                statusIndicator.classList.add('active');
                break;
            case 'error':
                statusIndicator.style.background = 'rgba(233, 69, 96, 0.1)';
                statusIndicator.style.borderColor = 'var(--danger)';
                statusIndicator.style.color = 'var(--danger)';
                break;
        }
    }

    updateVideoStatus() {
        // Simular atualizações periódicas do status
        setInterval(() => {
            // Aqui você pode adicionar lógica para atualizar métricas
            // baseadas no processamento real do backend
        }, 2000);
    }
}

// Inicializar quando o DOM estiver carregado
document.addEventListener('DOMContentLoaded', () => {
    new MicroExpressionUI();
});