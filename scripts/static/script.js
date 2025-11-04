// RealTimeUpdater - Sistema de atualização em tempo real
class RealTimeUpdater {
    constructor() {
        this.metricsInterval = null;
        this.emotionInterval = null;
        this.statusInterval = null;
        this.modelStatusInterval = null;
        this.isUpdating = false;
        
        this.initializeRealTimeUpdates();
    }
    
    initializeRealTimeUpdates() {
        this.startMetricsUpdates();
        this.startEmotionUpdates();
        this.startStatusUpdates();
        this.startModelStatusUpdates();
        
        setInterval(() => this.refreshLogs(), 10000);
        
        this.setupEventListeners();
        
        this.isUpdating = true;
    }
    
    startMetricsUpdates() {
        this.metricsInterval = setInterval(() => {
            this.fetchCurrentMetrics();
        }, 2000);
    }
    
    startEmotionUpdates() {
        this.emotionInterval = setInterval(() => {
            this.fetchCurrentEmotion();
        }, 1000);
    }
    
    startStatusUpdates() {
        this.statusInterval = setInterval(() => {
            this.fetchSystemStatus();
        }, 5000);
    }
    
    startModelStatusUpdates() {
        this.modelStatusInterval = setInterval(() => {
            this.checkModelStatus();
        }, 3000);
    }
    
    async fetchCurrentMetrics() {
        try {
            const response = await fetch('/api/current_metrics');
            const metrics = await response.json();
            
            if (!metrics.error) {
                this.updateMetricsDisplay(metrics);
            }
        } catch (error) {
            console.error('Erro ao buscar métricas:', error);
        }
    }
    
    async fetchCurrentEmotion() {
        try {
            const response = await fetch('/api/live_emotion');
            const emotionData = await response.json();
            
            if (!emotionData.error) {
                this.updateEmotionDisplay(emotionData);
            }
        } catch (error) {
            console.error('Erro ao buscar emoção atual:', error);
        }
    }
    
    async fetchSystemStatus() {
        try {
            const response = await fetch('/api/system_status');
            const status = await response.json();
            
            if (!status.error) {
                this.updateSystemStatus(status);
            }
        } catch (error) {
            console.error('Erro ao buscar status do sistema:', error);
        }
    }
    
    async checkModelStatus() {
        try {
            const response = await fetch('/api/model_status');
            const status = await response.json();
            
            this.updateModelStatusDisplay(status);
        } catch (error) {
            console.error('Erro ao verificar status do modelo:', error);
        }
    }
    
    updateMetricsDisplay(metrics) {
        const blinkElement = document.querySelector('.metric-item:nth-child(3) .metric-value');
        if (blinkElement) {
            blinkElement.textContent = metrics.blink_count || '0';
            blinkElement.className = 'metric-value blink-count';
        }
        
        const microIndexElement = document.querySelector('.metric-item:nth-child(4) .metric-value');
        if (microIndexElement) {
            microIndexElement.textContent = (metrics.micro_index || 0).toFixed(3);
            microIndexElement.className = 'metric-value micro-index';
        }
        
        this.updateSystemStatusIndicator(metrics);
        this.updateEarDisplay(metrics.ear_value);
    }
    
    updateSystemStatusIndicator(metrics) {
        const statusElement = document.getElementById('status-text');
        const statusDot = document.querySelector('.status-dot');
        
        if (statusElement && statusDot) {
            if (metrics.models_loaded && metrics.system_active) {
                statusElement.textContent = 'SISTEMA ATIVO';
                statusElement.style.color = '#00ff00';
                statusDot.style.backgroundColor = '#00ff00';
            } else if (metrics.models_loading) {
                statusElement.textContent = 'CARREGANDO MODELOS...';
                statusElement.style.color = '#ffa500';
                statusDot.style.backgroundColor = '#ffa500';
            } else {
                statusElement.textContent = 'INICIANDO...';
                statusElement.style.color = '#ff4444';
                statusDot.style.backgroundColor = '#ff4444';
            }
        }
    }
    
    updateEarDisplay(earValue) {
        let earElement = document.querySelector('.ear-display');
        if (!earElement) {
            const metricsGrid = document.querySelector('.metrics-grid');
            if (metricsGrid) {
                const earItem = document.createElement('div');
                earItem.className = 'metric-item';
                earItem.innerHTML = `
                    <div class="metric-icon">
                        <i class="fas fa-eye"></i>
                    </div>
                    <div class="metric-info">
                        <span class="metric-label">EAR Atual</span>
                        <span class="metric-value ear-display">${earValue ? earValue.toFixed(3) : '0.000'}</span>
                    </div>
                `;
                metricsGrid.appendChild(earItem);
            }
        } else {
            earElement.textContent = earValue ? earValue.toFixed(3) : '0.000';
        }
    }
    
    updateModelStatusDisplay(status) {
        const statusElement = document.getElementById('status-text');
        if (statusElement) {
            if (status.id_model_loaded && status.models_loaded) {
                statusElement.textContent = `SISTEMA ATIVO - ${status.registered_users} PESSOAS`;
                statusElement.style.color = '#00ff00';
            } else if (status.models_loading) {
                statusElement.textContent = 'CARREGANDO MODELOS...';
                statusElement.style.color = '#ffa500';
            } else {
                statusElement.textContent = 'MODELO NAO CARREGADO';
                statusElement.style.color = '#ff4444';
            }
        }
        
        this.updateSystemInfo(status);
    }
    
    updateSystemInfo(status) {
        const infoItems = document.querySelectorAll('.info-item');
        
        if (infoItems.length >= 2) {
            const recognitionItem = infoItems[1];
            if (recognitionItem) {
                const span = recognitionItem.querySelector('span');
                if (span) {
                    if (status.id_model_loaded) {
                        span.textContent = `Reconhecimento Facial: ${status.registered_users} pessoas`;
                        span.style.color = '#00ff00';
                    } else {
                        span.textContent = 'Reconhecimento Facial: Inativo';
                        span.style.color = '#ff4444';
                    }
                }
            }
        }
        
        this.showRegisteredUsers(status.registered_names);
    }
    
    updateEmotionDisplay(emotionData) {
        this.updateCurrentEmotionCard(emotionData);
        this.updateVideoEmotionIndicator(emotionData);
    }
    
    updateCurrentEmotionCard(emotionData) {
        let emotionCard = document.getElementById('current-emotion-card');
        
        if (!emotionCard) {
            const analyticsSidebar = document.querySelector('.analytics-sidebar');
            if (analyticsSidebar) {
                emotionCard = document.createElement('div');
                emotionCard.id = 'current-emotion-card';
                emotionCard.className = `emotion-card current emotion-${emotionData.emotion || 'neutral'}`;
                emotionCard.innerHTML = `
                    <h3><i class="fas fa-heartbeat"></i> Emoção Atual</h3>
                    <div class="emotion-content">
                        <div class="current-emotion">
                            <span class="emotion-label">${this.capitalizeFirst(emotionData.emotion) || 'Neutral'}</span>
                            <div class="emotion-probability">
                                <div class="probability-bar">
                                    <div class="probability-fill" style="width: ${(emotionData.probability || 0) * 100}%"></div>
                                    <span class="probability-text">${((emotionData.probability || 0) * 100).toFixed(1)}%</span>
                                </div>
                            </div>
                        </div>
                        <div class="emotion-method">
                            <small>Método: ${emotionData.method || 'simple'}</small>
                        </div>
                        <div class="emotion-timestamp">
                            <small>${new Date().toLocaleTimeString()}</small>
                        </div>
                    </div>
                `;
                analyticsSidebar.insertBefore(emotionCard, analyticsSidebar.firstChild);
            }
        } else {
            const emotionLabel = emotionCard.querySelector('.emotion-label');
            const probabilityFill = emotionCard.querySelector('.probability-fill');
            const probabilityText = emotionCard.querySelector('.probability-text');
            const methodElement = emotionCard.querySelector('.emotion-method small');
            const timestampElement = emotionCard.querySelector('.emotion-timestamp small');
            
            if (emotionLabel) emotionLabel.textContent = this.capitalizeFirst(emotionData.emotion) || 'Neutral';
            if (probabilityFill) probabilityFill.style.width = `${(emotionData.probability || 0) * 100}%`;
            if (probabilityText) probabilityText.textContent = `${((emotionData.probability || 0) * 100).toFixed(1)}%`;
            if (methodElement) methodElement.textContent = `Método: ${emotionData.method || 'simple'}`;
            if (timestampElement) timestampElement.textContent = new Date().toLocaleTimeString();
            
            emotionCard.className = `emotion-card current emotion-${emotionData.emotion || 'neutral'}`;
        }
    }
    
    updateVideoEmotionIndicator(emotionData) {
        let indicator = document.getElementById('emotion-indicator');
        
        if (!indicator) {
            const videoContainer = document.querySelector('.video-container');
            if (videoContainer) {
                indicator = document.createElement('div');
                indicator.id = 'emotion-indicator';
                indicator.className = `emotion-indicator emotion-${emotionData.emotion || 'neutral'}`;
                indicator.innerHTML = `
                    <div class="indicator-content">
                        <span class="indicator-label">${this.capitalizeFirst(emotionData.emotion) || 'Neutral'}</span>
                        <span class="indicator-probability">${((emotionData.probability || 0) * 100).toFixed(0)}%</span>
                    </div>
                `;
                videoContainer.appendChild(indicator);
            }
        } else {
            indicator.className = `emotion-indicator emotion-${emotionData.emotion || 'neutral'}`;
            const label = indicator.querySelector('.indicator-label');
            const probability = indicator.querySelector('.indicator-probability');
            
            if (label) label.textContent = this.capitalizeFirst(emotionData.emotion) || 'Neutral';
            if (probability) probability.textContent = `${((emotionData.probability || 0) * 100).toFixed(0)}%`;
        }
    }
    
    updateSystemStatus(status) {
        const cameraStatus = document.querySelector('.camera-status');
        if (cameraStatus) {
            cameraStatus.textContent = status.camera_active ? 'Câmera Ativa' : 'Câmera Inativa';
            cameraStatus.style.color = status.camera_active ? '#00ff00' : '#ff4444';
        }
        
        const processingInfo = document.querySelector('.info-item:nth-child(1) span');
        if (processingInfo) {
            processingInfo.textContent = status.processing_active ? 
                'Processamento: Tempo Real' : 'Processamento: Inativo';
        }
    }
    
    showRegisteredUsers(userNames) {
        let usersContainer = document.getElementById('registered-users');
        
        if (!usersContainer && userNames && userNames.length > 0) {
            const techCard = document.querySelector('.tech-card');
            if (techCard) {
                usersContainer = document.createElement('div');
                usersContainer.id = 'registered-users';
                usersContainer.className = 'users-list';
                usersContainer.innerHTML = `
                    <h4><i class="fas fa-users"></i> Pessoas Cadastradas</h4>
                    <div class="users-grid">
                        ${userNames.map(name => `
                            <span class="user-badge">${name}</span>
                        `).join('')}
                    </div>
                `;
                techCard.appendChild(usersContainer);
            }
        } else if (usersContainer && userNames) {
            if (userNames.length > 0) {
                usersContainer.innerHTML = `
                    <h4><i class="fas fa-users"></i> Pessoas Cadastradas</h4>
                    <div class="users-grid">
                        ${userNames.map(name => `
                            <span class="user-badge">${name}</span>
                        `).join('')}
                    </div>
                `;
            } else {
                usersContainer.innerHTML = `
                    <h4><i class="fas fa-users"></i> Pessoas Cadastradas</h4>
                    <div class="no-users">Nenhuma pessoa cadastrada</div>
                `;
            }
        }
    }
    
    async refreshLogs() {
        try {
            const response = await fetch('/api/recent_logs');
            const logs = await response.json();
            
            this.updateLogsTable(logs);
            this.updateStats();
        } catch (error) {
            console.error('Erro ao atualizar logs:', error);
        }
    }
    
    updateLogsTable(logs) {
        const tableBody = document.getElementById('logs-table-body');
        if (!tableBody) return;
        
        tableBody.innerHTML = '';
        
        if (logs.length === 0) {
            tableBody.innerHTML = '<tr><td colspan="6" class="no-logs">Nenhum log encontrado</td></tr>';
            return;
        }
        
        const recentLogs = logs.slice(0, 10);
        
        recentLogs.forEach((log, index) => {
            const row = document.createElement('tr');
            row.className = `log-row ${index === 0 ? 'new' : ''}`;
            row.setAttribute('data-prob', Math.round((log.prob || 0) * 100));
            
            const timeDisplay = log.time_display || 
                              (log.timestamp ? new Date(log.timestamp).toLocaleTimeString() : 'N/A');
            
            row.innerHTML = `
                <td class="log-time">${timeDisplay}</td>
                <td class="log-user">${log.id_name || 'desconhecido'}</td>
                <td class="log-emotion">
                    <span class="emotion-badge emotion-${log.emotion || 'neutral'}">
                        <i class="fas ${this.getEmotionIcon(log.emotion)}"></i>
                        ${this.capitalizeFirst(log.emotion) || 'Neutral'}
                    </span>
                </td>
                <td class="log-probability">
                    <div class="probability-bar">
                        <div class="probability-fill" style="width: ${(log.prob || 0) * 100}%"></div>
                        <span class="probability-text">${((log.prob || 0) * 100).toFixed(1)}%</span>
                    </div>
                </td>
                <td class="log-microindex">${(log.micro_index || 0).toFixed(3)}</td>
                <td class="log-blinks">${log.blink_count || 0}</td>
            `;
            
            tableBody.appendChild(row);
        });
        
        setTimeout(() => {
            const newRows = document.querySelectorAll('.log-row.new');
            newRows.forEach(row => row.classList.remove('new'));
        }, 2000);
    }
    
    getEmotionIcon(emotion) {
        const icons = {
            'happy': 'fa-smile',
            'sad': 'fa-frown',
            'angry': 'fa-angry',
            'surprise': 'fa-surprise',
            'fear': 'fa-flushed',
            'neutral': 'fa-meh'
        };
        return icons[emotion] || 'fa-meh';
    }
    
    capitalizeFirst(string) {
        return string ? string.charAt(0).toUpperCase() + string.slice(1) : '';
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
        const statsContent = document.querySelector('.stats-content');
        if (!statsContent || !stats) return;
        
        if (stats.total_detections === 0) {
            statsContent.innerHTML = `
                <div class="no-stats">
                    <i class="fas fa-chart-bar"></i>
                    <span>Nenhuma estatística disponível</span>
                </div>
            `;
            return;
        }
        
        statsContent.innerHTML = `
            <div class="stat-item">
                <span class="stat-label">Total de Detecções:</span>
                <span class="stat-value">${stats.total_detections || 0}</span>
            </div>
            <div class="stat-item">
                <span class="stat-label">Emoção Mais Comum:</span>
                <span class="stat-value">${this.capitalizeFirst(stats.most_common_emotion) || 'N/A'}</span>
            </div>
            <div class="stat-item">
                <span class="stat-label">Probabilidade Média:</span>
                <span class="stat-value">${((stats.avg_probability || 0) * 100).toFixed(1)}%</span>
            </div>
            <div class="stat-item">
                <span class="stat-label">Usuários Únicos:</span>
                <span class="stat-value">${stats.unique_users || 0}</span>
            </div>
        `;
        
        this.updateLogsHeaderBadges(stats);
    }
    
    updateLogsHeaderBadges(stats) {
        const totalBadge = document.querySelector('.stat-badge:nth-child(1)');
        const usersBadge = document.querySelector('.stat-badge:nth-child(2)');
        
        if (totalBadge) {
            totalBadge.innerHTML = `<i class="fas fa-database"></i> Total: ${stats.total_detections || 0}`;
        }
        if (usersBadge) {
            usersBadge.innerHTML = `<i class="fas fa-user"></i> Usuários: ${stats.unique_users || 0}`;
        }
    }
    
    setupEventListeners() {
        const refreshButton = document.getElementById('refresh-logs');
        if (refreshButton) {
            refreshButton.addEventListener('click', () => {
                this.refreshLogs();
                this.showNotification('Logs atualizados!', 'success');
            });
        }
        
        const reloadButton = document.getElementById('reload-models');
        if (reloadButton) {
            reloadButton.addEventListener('click', async () => {
                try {
                    const response = await fetch('/api/reload_models');
                    const result = await response.json();
                    
                    if (result.status === 'success') {
                        this.showNotification('Modelos sendo recarregados...', 'info');
                        
                        setTimeout(() => {
                            this.checkModelStatus();
                        }, 3000);
                    } else {
                        this.showNotification('Erro ao recarregar modelos', 'error');
                    }
                } catch (error) {
                    console.error('Erro ao recarregar modelos:', error);
                    this.showNotification('Erro ao recarregar modelos', 'error');
                }
            });
        }
        
        const viewAllButton = document.getElementById('view-all-logs');
        if (viewAllButton) {
            viewAllButton.addEventListener('click', () => {
                this.showAllLogs();
            });
        }
    }
    
    async showAllLogs() {
        try {
            const response = await fetch('/api/emotion_logs');
            const allLogs = await response.json();
            
            if (allLogs.length > 0) {
                this.createLogsModal(allLogs);
            } else {
                this.showNotification('Nenhum log disponível', 'info');
            }
        } catch (error) {
            console.error('Erro ao buscar todos os logs:', error);
            this.showNotification('Erro ao carregar logs', 'error');
        }
    }
    
    createLogsModal(logs) {
        const modal = document.createElement('div');
        modal.className = 'modal-overlay';
        modal.innerHTML = `
            <div class="modal-content">
                <div class="modal-header">
                    <h3>Todos os Logs de Emoções</h3>
                    <button class="modal-close">&times;</button>
                </div>
                <div class="modal-body">
                    <div class="logs-table-container">
                        <table class="logs-table">
                            <thead>
                                <tr>
                                    <th>Data/Hora</th>
                                    <th>Usuário</th>
                                    <th>Emoção</th>
                                    <th>Probabilidade</th>
                                    <th>Micro-índice</th>
                                    <th>Piscadas</th>
                                </tr>
                            </thead>
                            <tbody>
                                ${logs.map(log => `
                                    <tr>
                                        <td>${new Date(log.timestamp).toLocaleString()}</td>
                                        <td>${log.id_name || 'desconhecido'}</td>
                                        <td>
                                            <span class="emotion-badge emotion-${log.emotion || 'neutral'}">
                                                ${this.capitalizeFirst(log.emotion) || 'Neutral'}
                                            </span>
                                        </td>
                                        <td>${((log.prob || 0) * 100).toFixed(1)}%</td>
                                        <td>${(log.micro_index || 0).toFixed(3)}</td>
                                        <td>${log.blink_count || 0}</td>
                                    </tr>
                                `).join('')}
                            </tbody>
                        </table>
                    </div>
                </div>
                <div class="modal-footer">
                    <button class="btn btn-primary" id="close-modal">Fechar</button>
                </div>
            </div>
        `;
        
        document.body.appendChild(modal);
        
        modal.querySelector('.modal-close').addEventListener('click', () => {
            document.body.removeChild(modal);
        });
        
        modal.querySelector('#close-modal').addEventListener('click', () => {
            document.body.removeChild(modal);
        });
        
        modal.addEventListener('click', (e) => {
            if (e.target === modal) {
                document.body.removeChild(modal);
            }
        });
    }
    
    showNotification(message, type = 'info') {
        const notification = document.createElement('div');
        notification.className = `notification notification-${type}`;
        notification.innerHTML = `
            <div class="notification-content">
                <i class="fas ${this.getNotificationIcon(type)}"></i>
                <span>${message}</span>
            </div>
        `;
        
        document.body.appendChild(notification);
        
        setTimeout(() => notification.classList.add('show'), 100);
        
        setTimeout(() => {
            notification.classList.remove('show');
            setTimeout(() => {
                if (notification.parentNode) {
                    document.body.removeChild(notification);
                }
            }, 300);
        }, 3000);
    }
    
    getNotificationIcon(type) {
        const icons = {
            'success': 'fa-check-circle',
            'error': 'fa-exclamation-circle',
            'warning': 'fa-exclamation-triangle',
            'info': 'fa-info-circle'
        };
        return icons[type] || 'fa-info-circle';
    }
    
    destroy() {
        if (this.metricsInterval) clearInterval(this.metricsInterval);
        if (this.emotionInterval) clearInterval(this.emotionInterval);
        if (this.statusInterval) clearInterval(this.statusInterval);
        if (this.modelStatusInterval) clearInterval(this.modelStatusInterval);
        this.isUpdating = false;
    }
}

// Inicializar quando o DOM estiver carregado
document.addEventListener('DOMContentLoaded', function() {
    window.realTimeUpdater = new RealTimeUpdater();
    
    const loading = document.getElementById('loading');
    const mainContent = document.getElementById('main-content');
    
    if (loading && mainContent) {
        loading.style.display = 'none';
        mainContent.style.display = 'block';
    }
    
    const tooltips = document.querySelectorAll('[data-tooltip]');
    tooltips.forEach(element => {
        element.addEventListener('mouseenter', function(e) {
            const tooltip = document.createElement('div');
            tooltip.className = 'tooltip';
            tooltip.textContent = this.getAttribute('data-tooltip');
            document.body.appendChild(tooltip);
            
            const rect = this.getBoundingClientRect();
            tooltip.style.left = rect.left + (rect.width / 2) - (tooltip.offsetWidth / 2) + 'px';
            tooltip.style.top = rect.top - tooltip.offsetHeight - 5 + 'px';
            
            this.tooltip = tooltip;
        });
        
        element.addEventListener('mouseleave', function() {
            if (this.tooltip && this.tooltip.parentNode) {
                document.body.removeChild(this.tooltip);
            }
        });
    });
    
    const forms = document.querySelectorAll('form');
    forms.forEach(form => {
        form.addEventListener('submit', function(e) {
            e.preventDefault();
        });
    });
});

// Exportar para uso global
window.RealTimeUpdater = RealTimeUpdater;