import React from 'react'
import DeepRLTradingBot from './components/DeepRLTradingBot'

function App() {
  return (
    <div style={{ maxWidth: '1200px', margin: '0 auto', padding: '20px' }}>
      <h1>RL Trading Bot Simulator</h1>
      <DeepRLTradingBot />
    </div>
  )
}

export default App