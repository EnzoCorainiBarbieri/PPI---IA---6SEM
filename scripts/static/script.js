// static/script.js
class MicroExpressionUI {
    constructor() {
        this.init();
    }

    init() {
        this.bindEvents();
        this.updateVideoStatus();
        this.setupProbabilityBars();
        this.startLogsAutoRefresh();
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

        // Botão de atualizar logs
        document.getElementById('refresh-logs').addEventListener('click', () => {
            this.refreshLogs();
        });

        // Botão de ver todos os logs
        document.getElementById('view-all-logs').addEventListener('click', () => {
            this.viewAllLogs();
        });
    }

    setupProbabilityBars() {
        // Configurar as barras de probabilidade baseado nos dados
        const logRows = document.querySelectorAll('.log-row');
        logRows.forEach(row => {
            const probability = row.getAttribute('data-prob');
            const fill = row.querySelector('.probability-fill');
            if (fill && probability) {
                fill.style.width = probability + '%';
            }
        });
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
                statusIndicator.style.background = 'rgba(231, 76, 60, 0.1)';
                statusIndicator.style.borderColor = 'var(--danger)';
                statusIndicator.style.color = 'var(--danger)';
                break;
            case 'warning':
                statusIndicator.style.background = 'rgba(243, 156, 18, 0.1)';
                statusIndicator.style.borderColor = 'var(--warning)';
                statusIndicator.style.color = 'var(--warning)';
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

    startLogsAutoRefresh() {
        // Atualizar logs automaticamente a cada 10 segundos
        setInterval(() => {
            this.refreshLogs();
        }, 10000);
    }

    async refreshLogs() {
        try {
            const response = await fetch('/api/recent_logs');
            const logs = await response.json();
            this.updateLogsTable(logs);
            
            // Atualizar estatísticas também
            this.updateStats();
            
        } catch (error) {
            console.error('Erro ao atualizar logs:', error);
        }
    }

    updateLogsTable(logs) {
        const tableBody = document.getElementById('logs-table-body');
        
        if (!logs || logs.length === 0) {
            tableBody.innerHTML = '<tr><td colspan="6" class="no-logs">Nenhum log encontrado</td></tr>';
            return;
        }

        let html = '';
        
        // Ordenar logs por timestamp (mais recentes primeiro)
        logs.sort((a, b) => new Date(b.timestamp) - new Date(a.timestamp));
        
        logs.forEach(log => {
            const time = this.formatTime(log.timestamp);
            const emotionIcon = this.getEmotionIcon(log.emotion);
            const probability = (log.prob * 100).toFixed(1);
            const microIndex = parseFloat(log.micro_index).toFixed(3);
            const probabilityPercent = Math.round(log.prob * 100);
            
            // CORREÇÃO: Use log.emotion diretamente sem truncar
            const emotionText = log.emotion || 'neutral';
            
            html += `
                <tr class="log-row" data-prob="${probabilityPercent}">
                    <td class="log-time">${time}</td>
                    <td class="log-user">${log.id_name}</td>
                    <td class="log-emotion">
                        <span class="emotion-badge emotion-${emotionText}">
                            <i class="fas ${emotionIcon}"></i>
                            ${emotionText}  <!-- TEXTO COMPLETO AQUI -->
                        </span>
                    </td>
                    <td class="log-probability">
                        <div class="probability-bar">
                            <div class="probability-fill"></div>
                            <span class="probability-text">${probability}%</span>
                        </div>
                    </td>
                    <td class="log-microindex">${microIndex}</td>
                    <td class="log-blinks">${log.blink_count}</td>
                </tr>
            `;
        });
        
        tableBody.innerHTML = html;
        
        // Configurar as barras após atualizar a tabela
        setTimeout(() => this.setupProbabilityBars(), 100);
    }

    async updateStats() {
        try {
            const response = await fetch('/api/emotion_stats');
            const stats = await response.json();
            this.updateStatsDisplay(stats);
        } catch (error) {
            console.error('Erro ao atualizar estatísticas:', error);
        }
    }

    updateStatsDisplay(stats) {
        // Atualizar badges no header dos logs
        const totalBadge = document.querySelector('.stat-badge:nth-child(1)');
        const usersBadge = document.querySelector('.stat-badge:nth-child(2)');
        
        if (totalBadge && stats.total_detections !== undefined) {
            totalBadge.innerHTML = `<i class="fas fa-database"></i> Total: ${stats.total_detections}`;
        }
        
        if (usersBadge && stats.unique_users !== undefined) {
            usersBadge.innerHTML = `<i class="fas fa-user"></i> Usuários: ${stats.unique_users}`;
        }
    }

    formatTime(timestamp) {
        if (!timestamp) return 'N/A';
        
        try {
            const date = new Date(timestamp);
            return date.toLocaleTimeString('pt-BR', {
                hour: '2-digit',
                minute: '2-digit',
                second: '2-digit'
            });
        } catch (error) {
            // Fallback para formato ISO
            if (timestamp.includes('T')) {
                return timestamp.split('T')[1].split('.')[0];
            }
            return timestamp;
        }
    }

    getEmotionIcon(emotion) {
        const iconMap = {
            'happy': 'fa-smile',
            'sad': 'fa-frown',
            'angry': 'fa-angry',
            'surprise': 'fa-surprise',
            'fear': 'fa-flushed',
            'neutral': 'fa-meh',
            'disgust': 'fa-grimace'
        };
        
        return iconMap[emotion] || 'fa-meh';
    }

    viewAllLogs() {
        // Em uma implementação real, isso abriria um modal ou nova página
        // com todos os logs. Por enquanto, vamos apenas recarregar a página
        window.location.reload();
    }

    // Método para simular dados em tempo real (para demonstração)
    simulateRealTimeUpdates() {
        setInterval(() => {
            // Atualizar FPS aleatoriamente
            const fps = 25 + Math.floor(Math.random() * 10);
            const fpsElement = document.querySelector('.fps-counter span');
            if (fpsElement) {
                fpsElement.textContent = `${fps} FPS`;
            }
            
            // Atualizar contagem de piscadas (simulação)
            const blinkElement = document.querySelector('.metric-item:nth-child(3) .metric-value');
            if (blinkElement && Math.random() > 0.8) {
                const currentBlinks = parseInt(blinkElement.textContent) || 0;
                blinkElement.textContent = currentBlinks + 1;
            }
            
            // Atualizar micro-índice (simulação)
            const microElement = document.querySelector('.metric-item:nth-child(4) .metric-value');
            if (microElement) {
                const currentValue = parseFloat(microElement.textContent) || 0;
                const newValue = Math.max(0, Math.min(1, currentValue + (Math.random() * 0.2 - 0.1)));
                microElement.textContent = newValue.toFixed(3);
            }
            
        }, 2000);
    }
}

// Inicializar quando o DOM estiver carregado
document.addEventListener('DOMContentLoaded', () => {
    const app = new MicroExpressionUI();
    
    // Iniciar simulação de atualizações em tempo real (apenas para demonstração)
    app.simulateRealTimeUpdates();
    
    // Fazer uma atualização inicial dos logs
    setTimeout(() => {
        app.refreshLogs();
    }, 1000);
});