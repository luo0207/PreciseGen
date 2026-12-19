// Auto-play videos when they come into viewport
const observerOptions = {
    threshold: 0.5,
    rootMargin: '0px'
};

const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
        const video = entry.target;
        if (entry.isIntersecting) {
            video.play().catch(e => console.log('Autoplay prevented:', e));
        } else {
            video.pause();
        }
    });
}, observerOptions);

// Observe all videos
document.querySelectorAll('video:not([controls])').forEach(video => {
    observer.observe(video);
});

// Handle visibility change
document.addEventListener('visibilitychange', () => {
    const videos = document.querySelectorAll('video');
    if (document.hidden) {
        videos.forEach(video => video.pause());
    }
});

// Handle caption expand/collapse
function initCaptionToggles() {
    const captions = document.querySelectorAll('.video-caption');

    captions.forEach(caption => {
        // Wrap existing content in caption-content div
        const content = caption.innerHTML;
        caption.innerHTML = `
            <div class="caption-content">${content}</div>
            <button class="caption-toggle" aria-label="Toggle caption">+</button>
        `;

        const contentDiv = caption.querySelector('.caption-content');
        const toggleBtn = caption.querySelector('.caption-toggle');

        if (contentDiv.innerHTML.length <= 50) {
            // If caption is short, remove toggle button
            toggleBtn.style.display = 'none';
            return;
        }
        toggleBtn.addEventListener('click', () => {
            contentDiv.classList.toggle('expanded');
            toggleBtn.textContent = contentDiv.classList.contains('expanded') ? '−' : '+';
        });
    });
}

// Initialize caption toggles after DOM is loaded
initCaptionToggles();

document.addEventListener('DOMContentLoaded', function() {
    var code = document.getElementById('bibtexCode');

    // Bottom copy icon button
    var copyBtn = document.getElementById('copyCitationBtn');
    if (copyBtn && code) {
        copyBtn.addEventListener('click', function() {
            navigator.clipboard.writeText(code.innerText).then(function() {
                var icon = copyBtn.querySelector('i');
                icon.className = 'fas fa-check';
                setTimeout(function() { icon.className = 'far fa-copy'; }, 2000);
            });
        });
    }

    // Top BibTeX header button
    var bibtexLink = document.getElementById('bibtexLink');
    if (bibtexLink && code) {
        bibtexLink.addEventListener('click', function(e) {
            e.preventDefault();
            navigator.clipboard.writeText(code.innerText).then(function() {
                var textSpan = bibtexLink.querySelector('span:last-child');
                var orig = textSpan.innerText;
                textSpan.innerText = 'Copied!';
                setTimeout(function() { textSpan.innerText = orig; }, 2000);
            });
        });
    }
});
