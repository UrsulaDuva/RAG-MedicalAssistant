/**
 * 医疗用药智能问答系统 - 前端交互逻辑
 */

// 配置
const CONFIG = {
    API_BASE: '',
    WS_URL: `ws://${window.location.host}/api/stream`,
    RECONNECT_INTERVAL: 3000,
    MAX_RECONNECT: 5
};

// 状态
const state = {
    sessionId: null,
    ws: null,
    isTyping: false,
    reconnectCount: 0,
    messageBuffer: ''
};

// 初始化
document.addEventListener('DOMContentLoaded', () => {
    initWebSocket();
    initEventListeners();
    createNewSession();
});

// 初始化WebSocket
function initWebSocket() {
    try {
        state.ws = new WebSocket(CONFIG.WS_URL);

        state.ws.onopen = () => {
            console.log('WebSocket连接成功');
            state.reconnectCount = 0;
        };

        state.ws.onmessage = (event) => {
            handleWebSocketMessage(event.data);
        };

        state.ws.onclose = () => {
            console.log('WebSocket连接关闭');
            handleReconnect();
        };

        state.ws.onerror = (error) => {
            console.error('WebSocket错误:', error);
        };

    } catch (error) {
        console.error('WebSocket初始化失败:', error);
        // 回退到HTTP
    }
}

// 处理WebSocket消息
function handleWebSocketMessage(data) {
    try {
        const message = JSON.parse(data);

        switch (message.type) {
            case 'token':
                appendToken(message.token);
                break;
            case 'end':
                finishResponse();
                break;
            case 'error':
                showError(message.message);
                break;
        }
    } catch (error) {
        console.error('解析消息失败:', error);
    }
}

// 处理重连
function handleReconnect() {
    if (state.reconnectCount < CONFIG.MAX_RECONNECT) {
        state.reconnectCount++;
        console.log(`尝试重连 (${state.reconnectCount}/${CONFIG.MAX_RECONNECT})`);
        setTimeout(initWebSocket, CONFIG.RECONNECT_INTERVAL);
    }
}

// 初始化事件监听
function initEventListeners() {
    const input = document.getElementById('userInput');
    const sendBtn = document.getElementById('sendBtn');

    // 输入框回车发送
    input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    // 自动调整输入框高度
    input.addEventListener('input', () => {
        input.style.height = 'auto';
        input.style.height = Math.min(input.scrollHeight, 150) + 'px';
    });
}

// 创建新会话
async function createNewSession() {
    try {
        const response = await fetch('/api/create_session', {
            method: 'POST'
        });

        const data = await response.json();
        state.sessionId = data.session_id;

        // 清空消息
        clearMessages();

        // 显示欢迎消息
        showWelcome();

        // 更新会话列表
        updateSessionList();

    } catch (error) {
        console.error('创建会话失败:', error);
        state.sessionId = generateUUID();
    }
}

// 发送消息
async function sendMessage() {
    const input = document.getElementById('userInput');
    const query = input.value.trim();

    if (!query || state.isTyping) {
        return;
    }

    // 清空输入框
    input.value = '';
    input.style.height = 'auto';

    // 添加用户消息
    appendMessage('user', query);

    // 获取来源过滤
    const sourceFilter = document.getElementById('sourceFilter')?.value || '';

    // 设置状态
    state.isTyping = true;
    updateSendButton();

    // 显示正在输入指示器
    showTypingIndicator();

    // 尝试WebSocket发送
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        state.ws.send(JSON.stringify({
            query: query,
            session_id: state.sessionId,
            source_filter: sourceFilter
        }));
    } else {
        // 回退到HTTP
        try {
            const response = await fetch('/api/query', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    query: query,
                    session_id: state.sessionId,
                    source_filter: sourceFilter
                })
            });

            const data = await response.json();
            removeTypingIndicator();
            appendMessage('assistant', data.answer);

        } catch (error) {
            removeTypingIndicator();
            showError('请求失败: ' + error.message);
        }

        state.isTyping = false;
        updateSendButton();
    }
}

// 追加消息
function appendMessage(role, content) {
    const container = document.getElementById('chatMessages');

    // 移除欢迎消息
    const welcome = container.querySelector('.welcome-message');
    if (welcome) {
        welcome.remove();
    }

    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${role}`;

    // 用户使用emoji，助手使用头像图片
    const avatarHtml = role === 'user'
        ? '<span class="avatar-emoji">👤</span>'
        : '<img src="/static/avatar.jpg" alt="助手" class="avatar-img">';

    messageDiv.innerHTML = `
        <div class="message-avatar">${avatarHtml}</div>
        <div class="message-content">${formatContent(content)}</div>
    `;

    container.appendChild(messageDiv);
    scrollToBottom();
}

// 追加Token（流式输出）
function appendToken(token) {
    removeTypingIndicator();

    // 查找或创建助手消息
    let messageDiv = document.getElementById('streaming-message');
    if (!messageDiv) {
        const container = document.getElementById('chatMessages');

        messageDiv = document.createElement('div');
        messageDiv.className = 'message assistant';
        messageDiv.id = 'streaming-message';
        messageDiv.innerHTML = `
            <div class="message-avatar"><img src="/static/avatar.jpg" alt="助手" class="avatar-img"></div>
            <div class="message-content"></div>
        `;

        container.appendChild(messageDiv);
    }

    const contentDiv = messageDiv.querySelector('.message-content');
    state.messageBuffer += token;
    contentDiv.innerHTML = formatContent(state.messageBuffer);

    scrollToBottom();
}

// 完成响应
function finishResponse() {
    const streamingMessage = document.getElementById('streaming-message');
    if (streamingMessage) {
        streamingMessage.removeAttribute('id');
    }

    state.isTyping = false;
    state.messageBuffer = '';
    updateSendButton();
}

// 显示正在输入指示器
function showTypingIndicator() {
    const container = document.getElementById('chatMessages');

    const indicatorDiv = document.createElement('div');
    indicatorDiv.className = 'message assistant';
    indicatorDiv.id = 'typing-indicator';
    indicatorDiv.innerHTML = `
        <div class="message-avatar"><img src="/static/avatar.jpg" alt="助手" class="avatar-img"></div>
        <div class="message-content">
            <div class="typing-indicator">
                <span></span>
                <span></span>
                <span></span>
            </div>
        </div>
    `;

    container.appendChild(indicatorDiv);
    scrollToBottom();
}

// 移除正在输入指示器
function removeTypingIndicator() {
    const indicator = document.getElementById('typing-indicator');
    if (indicator) {
        indicator.remove();
    }
}

// 显示错误
function showError(message) {
    appendMessage('assistant', `❌ ${message}`);
}

// 显示欢迎消息
function showWelcome() {
    const container = document.getElementById('chatMessages');
    container.innerHTML = `
        <div class="welcome-message">
            <h1>👋 您好！我是医疗用药智能助手</h1>
            <p>我可以帮您解答药品使用、用药指导、药物相互作用等问题</p>
            <div class="example-questions">
                <div class="example-question" onclick="askQuestion('阿司匹林的用法用量是什么？')">阿司匹林的用法用量是什么？</div>
                <div class="example-question" onclick="askQuestion('布洛芬有什么副作用？')">布洛芬有什么副作用？</div>
                <div class="example-question" onclick="askQuestion('头孢类抗生素过敏怎么办？')">头孢类抗生素过敏怎么办？</div>
            </div>
        </div>
    `;
}

// 清空消息
function clearMessages() {
    const container = document.getElementById('chatMessages');
    container.innerHTML = '';
}

// 提问示例问题
function askQuestion(question) {
    const input = document.getElementById('userInput');
    input.value = question;
    sendMessage();
}

// 更新发送按钮状态
function updateSendButton() {
    const btn = document.getElementById('sendBtn');
    btn.disabled = state.isTyping;
}

// 滚动到底部
function scrollToBottom() {
    const container = document.getElementById('chatMessages');
    container.scrollTop = container.scrollHeight;
}

// 格式化内容
function formatContent(content) {
    // Markdown基本格式化
    let formatted = content
        // 代码块
        .replace(/```(\w*)\n([\s\S]*?)```/g, '<pre><code class="language-$1">$2</code></pre>')
        // 行内代码
        .replace(/`([^`]+)`/g, '<code>$1</code>')
        // 粗体
        .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
        // 斜体
        .replace(/\*([^*]+)\*/g, '<em>$1</em>')
        // 标题
        .replace(/^### (.+)$/gm, '<h3>$1</h3>')
        .replace(/^## (.+)$/gm, '<h2>$1</h2>')
        .replace(/^# (.+)$/gm, '<h1>$1</h1>')
        // 列表
        .replace(/^- (.+)$/gm, '<li>$1</li>')
        .replace(/^(\d+)\. (.+)$/gm, '<li>$2</li>')
        // 段落
        .replace(/\n\n/g, '</p><p>')
        .replace(/\n/g, '<br>');

    // 包装列表
    if (formatted.includes('<li>')) {
        formatted = formatted.replace(/(<li>.*<\/li>)+/g, '<ul>$&</ul>');
    }

    return `<p>${formatted}</p>`;
}

// 更新会话列表
function updateSessionList() {
    const list = document.getElementById('chatList');
    if (!list) return;

    // 获取历史会话（从localStorage）
    const sessions = JSON.parse(localStorage.getItem('sessions') || '[]');

    list.innerHTML = sessions.map(s => `
        <div class="chat-item ${s.id === state.sessionId ? 'active' : ''}" onclick="switchSession('${s.id}')">
            <span>${s.title || '新对话'}</span>
            <button class="delete-btn" onclick="deleteSession('${s.id}', event)">✕</button>
        </div>
    `).join('');
}

// 切换会话
function switchSession(sessionId) {
    state.sessionId = sessionId;
    // 加载历史消息
    loadHistory(sessionId);
}

// 删除会话
async function deleteSession(sessionId, event) {
    event.stopPropagation();

    try {
        await fetch(`/api/history/${sessionId}`, {
            method: 'DELETE'
        });

        // 从本地存储移除
        const sessions = JSON.parse(localStorage.getItem('sessions') || '[]');
        const filtered = sessions.filter(s => s.id !== sessionId);
        localStorage.setItem('sessions', JSON.stringify(filtered));

        updateSessionList();

    } catch (error) {
        console.error('删除会话失败:', error);
    }
}

// 加载历史消息
async function loadHistory(sessionId) {
    try {
        const response = await fetch(`/api/history/${sessionId}`);
        const data = await response.json();

        clearMessages();

        data.history.forEach(msg => {
            appendMessage(msg.role, msg.content);
        });

    } catch (error) {
        console.error('加载历史失败:', error);
    }
}

// 生成UUID
function generateUUID() {
    return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, function(c) {
        const r = Math.random() * 16 | 0;
        const v = c === 'x' ? r : (r & 0x3 | 0x8);
        return v.toString(16);
    });
}

// 导出函数供HTML调用
window.createNewSession = createNewSession;
window.sendMessage = sendMessage;
window.askQuestion = askQuestion;
window.switchSession = switchSession;
window.deleteSession = deleteSession;