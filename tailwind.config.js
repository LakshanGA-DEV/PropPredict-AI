/** Colours and fonts for the dashboard. Rebuild static/styles.css after changing classes. */
module.exports = {
    content: ['./index.html', './static/app.js'],
    darkMode: 'class',
    theme: {
        extend: {
            fontFamily: { sans: ['Inter', 'sans-serif'], display: ['Space Grotesk', 'sans-serif'] },
            colors: {
                navy: '#0A0E27', electric: '#4361EE', violet: '#7209B7',
                cyan: '#4CC9F0', gold: '#F72585',
                'status-green': '#10B981', 'status-red': '#EF4444', 'status-amber': '#F59E0B'
            }
        }
    }
};
