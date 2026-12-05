// FurVision - JavaScript for Interactive Features

document.addEventListener('DOMContentLoaded', function() {
    // Mobile Navigation Toggle
    const hamburger = document.querySelector('.hamburger');
    const navMenu = document.querySelector('.nav-menu');
    
    if (hamburger) {
        hamburger.addEventListener('click', function() {
            const isOpen = hamburger.classList.toggle('active');
            navMenu.classList.toggle('active', isOpen);
            hamburger.setAttribute('aria-expanded', String(isOpen));
            hamburger.setAttribute('aria-label', isOpen ? 'Close navigation' : 'Open navigation');
        });
    }
    if (navMenu && hamburger) {
        navMenu.querySelectorAll('a').forEach(function(link) {
            link.addEventListener('click', function() {
                navMenu.classList.remove('active');
                hamburger.classList.remove('active');
                hamburger.setAttribute('aria-expanded', 'false');
                hamburger.setAttribute('aria-label', 'Open navigation');
            });
        });
    }

    // File Upload Handling
    const fileInput = document.getElementById('fileInput');
    const fileName = document.getElementById('fileName');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const uploadForm = document.getElementById('uploadForm');
    const uploadCard = document.getElementById('uploadCard');

    if (fileInput && fileName) {
        fileInput.addEventListener('change', function() {
            if (this.files && this.files[0]) {
                const file = this.files[0];
                fileName.textContent = file.name;
                fileName.style.display = 'block';
                
                // Enable analyze button
                if (analyzeBtn) {
                    analyzeBtn.disabled = false;
                }

                // Show preview if needed
                showImagePreview(file);
            }
        });
    }

    // Drag and Drop Functionality
    if (uploadCard) {
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            uploadCard.addEventListener(eventName, preventDefaults, false);
        });

        function preventDefaults(e) {
            e.preventDefault();
            e.stopPropagation();
        }

        ['dragenter', 'dragover'].forEach(eventName => {
            uploadCard.addEventListener(eventName, highlight, false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            uploadCard.addEventListener(eventName, unhighlight, false);
        });

        function highlight() {
            uploadCard.classList.add('highlight');
        }

        function unhighlight() {
            uploadCard.classList.remove('highlight');
        }

        uploadCard.addEventListener('drop', handleDrop, false);

        function handleDrop(e) {
            const dt = e.dataTransfer;
            const files = dt.files;
            fileInput.files = files;
            
            if (files && files[0]) {
                fileName.textContent = files[0].name;
                fileName.style.display = 'block';
                
                if (analyzeBtn) {
                    analyzeBtn.disabled = false;
                }
                
                showImagePreview(files[0]);
            }
        }
    }

    // Form Submission with Loading State
    if (uploadForm) {
        uploadForm.addEventListener('submit', function(e) {
            const file = fileInput.files[0];
            if (!file) {
                e.preventDefault();
                showNotification('Please select an image first!', 'error');
                return;
            }

            // Validate file type
            const allowedTypes = ['image/jpeg', 'image/jpg', 'image/png', 'image/gif'];
            if (!allowedTypes.includes(file.type)) {
                e.preventDefault();
                showNotification('Please upload a valid image file (JPG, PNG, GIF)!', 'error');
                return;
            }

            // Validate file size (max 10MB)
            if (file.size > 10 * 1024 * 1024) {
                e.preventDefault();
                showNotification('File size too large! Please upload images smaller than 10MB.', 'error');
                return;
            }

            // Show loading state
            showLoadingState();
        });
    }

    // Contact Form Handling
    const contactForm = document.querySelector('.message-form');
    if (contactForm) {
        contactForm.addEventListener('submit', function(e) {
            e.preventDefault();
            
            const formData = new FormData(this);
            const formObject = Object.fromEntries(formData);
            
            // Simple validation
            if (!formObject.name || !formObject.email || !formObject.message) {
                showNotification('Please fill in all required fields!', 'error');
                return;
            }

            if (!isValidEmail(formObject.email)) {
                showNotification('Please enter a valid email address!', 'error');
                return;
            }

            // Simulate form submission
            showNotification('Thank you for your message! We\'ll get back to you soon.', 'success');
            this.reset();
        });
    }

    // Smooth Scrolling for Anchor Links
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function (e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });
            }
        });
    });

    // Scroll to Top Functionality
    const scrollToTopBtn = document.createElement('button');
    scrollToTopBtn.innerHTML = '↑';
    scrollToTopBtn.className = 'scroll-to-top';
    scrollToTopBtn.style.display = 'none';
    document.body.appendChild(scrollToTopBtn);

    scrollToTopBtn.addEventListener('click', function() {
        window.scrollTo({
            top: 0,
            behavior: 'smooth'
        });
    });

    window.addEventListener('scroll', function() {
        if (window.pageYOffset > 300) {
            scrollToTopBtn.style.display = 'block';
        } else {
            scrollToTopBtn.style.display = 'none';
        }
    });

    // Animation on Scroll
    function initScrollAnimations() {
        const animatedElements = document.querySelectorAll('.feature-card, .disease-card, .step, .tech-card');
        
        const observer = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    entry.target.style.animation = 'fadeInUp 0.6s ease-out forwards';
                    observer.unobserve(entry.target);
                }
            });
        }, { threshold: 0.1 });

        animatedElements.forEach(el => {
            el.style.opacity = '0';
            el.style.transform = 'translateY(30px)';
            observer.observe(el);
        });
    }

    // Initialize animations
    initScrollAnimations();
});

// Utility Functions
function showImagePreview(file) {
    const reader = new FileReader();
    reader.onload = function(e) {
        const uploadCard = document.getElementById('uploadCard');
        if (uploadCard) {
            // Find or create preview element
            let preview = document.getElementById('imagePreview');
            if (!preview) {
                preview = document.createElement('img');
                preview.id = 'imagePreview';
                preview.style.cssText = `
                    max-width: 100%;
                    max-height: 200px;
                    border-radius: 8px;
                    margin: 15px 0;
                    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                `;
                // Insert before the file name
                const fileName = document.getElementById('fileName');
                uploadCard.insertBefore(preview, fileName);
            }
            preview.src = e.target.result;
            preview.style.display = 'inline-block';
            
            // Hide the default icon
            const icon = uploadCard.querySelector('.upload-icon');
            if (icon) icon.style.display = 'none';
        }
    };
    reader.readAsDataURL(file);
}

function showLoadingState() {
    const analyzeBtn = document.getElementById('analyzeBtn');
    if (analyzeBtn) {
        const originalText = analyzeBtn.innerHTML;
        analyzeBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analyzing...';
        analyzeBtn.disabled = true;
        
        // Revert after form submission (this is handled by page reload in Flask)
        setTimeout(() => {
            analyzeBtn.innerHTML = originalText;
            analyzeBtn.disabled = false;
        }, 3000);
    }
}

function showNotification(message, type = 'info') {
    // Remove existing notifications
    const existingNotifications = document.querySelectorAll('.notification');
    existingNotifications.forEach(notif => notif.remove());

    // Create new notification
    const notification = document.createElement('div');
    notification.className = `notification ${type}`;
    notification.innerHTML = `
        <div class="notification-content">
            <i class="fas fa-${getNotificationIcon(type)}"></i>
            <span>${message}</span>
        </div>
        <button class="notification-close" onclick="this.parentElement.remove()">
            <i class="fas fa-times"></i>
        </button>
    `;

    document.body.appendChild(notification);

    // Auto remove after 5 seconds
    setTimeout(() => {
        if (notification.parentElement) {
            notification.remove();
        }
    }, 5000);
}

function getNotificationIcon(type) {
    const icons = {
        success: 'check-circle',
        error: 'exclamation-triangle',
        warning: 'exclamation-circle',
        info: 'info-circle'
    };
    return icons[type] || 'info-circle';
}

function isValidEmail(email) {
    const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
    return emailRegex.test(email);
}

// Add CSS for notifications and scroll-to-top
const additionalStyles = `
    .notification {
        position: fixed;
        top: 100px;
        right: 20px;
        background: white;
        padding: 15px 20px;
        border-radius: 8px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        border-left: 4px solid #667eea;
        z-index: 10000;
        max-width: 400px;
        animation: slideInRight 0.3s ease-out;
    }

    .notification.success {
        border-left-color: #4CAF50;
    }

    .notification.error {
        border-left-color: #f44336;
    }

    .notification.warning {
        border-left-color: #ff9800;
    }

    .notification-content {
        display: flex;
        align-items: center;
        gap: 10px;
    }

    .notification-close {
        background: none;
        border: none;
        cursor: pointer;
        padding: 5px;
        margin-left: 10px;
        opacity: 0.7;
        transition: opacity 0.3s;
    }

    .notification-close:hover {
        opacity: 1;
    }

    .scroll-to-top {
        position: fixed;
        bottom: 30px;
        right: 30px;
        width: 50px;
        height: 50px;
        border-radius: 50%;
        background: #667eea;
        color: white;
        border: none;
        cursor: pointer;
        font-size: 20px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        transition: all 0.3s ease;
        z-index: 1000;
    }

    .scroll-to-top:hover {
        background: #5a6fd8;
        transform: translateY(-2px);
    }

    @keyframes slideInRight {
        from {
            transform: translateX(100%);
            opacity: 0;
        }
        to {
            transform: translateX(0);
            opacity: 1;
        }
    }

    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    .upload-card.highlight {
        border-color: #667eea;
        background: rgba(102, 126, 234, 0.05);
    }

    .loading {
        opacity: 0.7;
        pointer-events: none;
    }
`;

// Inject additional styles
const styleSheet = document.createElement('style');
styleSheet.textContent = additionalStyles;
document.head.appendChild(styleSheet);
