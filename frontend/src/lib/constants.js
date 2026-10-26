export const SERVICE_UNAVAILABLE_MESSAGE = 'Service temporarily unavailable.'

// The order here is the order probabilities are displayed in.
export const CATEGORY_ORDER = ['At-Risk', 'Average', 'Excellent']

// `tone` maps to a CSS class (see App.css). Colour is never the only signal:
// every category also has an icon and a text label.
export const CATEGORY_DETAILS = {
  Excellent: {
    tone: 'excellent',
    icon: '✓',
    advice: 'This profile matches students who typically perform very well. Keep up the routine.',
  },
  Average: {
    tone: 'average',
    icon: '–',
    advice: 'This profile matches students who perform around the middle. A little more study time or attendance could move the needle.',
  },
  'At-Risk': {
    tone: 'at-risk',
    icon: '!',
    advice: 'This profile matches students who often struggle. Extra support, regular attendance and more practice would help.',
  },
}

export const FALLBACK_CATEGORY = {
  tone: 'neutral',
  icon: '?',
  advice: 'The model returned a category this page does not recognise.',
}
