let optimizationHistory = [];
        
        // Check curvature along search direction d^T * H * d
        function checkCurvature(func, x, y, dx, dy, h = 1e-5) {
            // Normalize direction vector first
            const norm = Math.sqrt(dx*dx + dy*dy);
            if (norm < 1e-12) return 0;
            dx = dx / norm;
            dy = dy / norm;
            
            // Compute gradient at current point
            const [gx1, gy1] = numericalGradient(func, x, y, h);
            
            // Compute gradient at x + h*d
            const [gx2, gy2] = numericalGradient(func, x + h * dx, y + h * dy, h);
            
            // d^T * H * d ≈ d^T * (∇f(x+hd) - ∇f(x)) / h
            const curvature = (dx * (gx2 - gx1) + dy * (gy2 - gy1)) / h;
            
            return curvature;
        }
        
        // Estimate Hessian eigenvalues to detect saddle points
        function estimateHessianEigenvalues(func, x, y, h = 1e-4) {
            try {
                // Compute Hessian matrix numerically with better accuracy
                const f = func(x, y);
                
                // Second derivatives using central differences
                const H11 = (func(x + h, y) - 2 * f + func(x - h, y)) / (h * h);
                const H22 = (func(x, y + h) - 2 * f + func(x, y - h)) / (h * h);
                const H12 = (func(x + h, y + h) - func(x + h, y - h) - func(x - h, y + h) + func(x - h, y - h)) / (4 * h * h);
                
                // Check for numerical issues
                if (!isFinite(H11) || !isFinite(H22) || !isFinite(H12)) {
                    return { eigenvalues: [], hasNegative: false, hasPositive: false };
                }
                
                // Eigenvalues of 2x2 matrix [[H11, H12], [H12, H22]]
                const trace = H11 + H22;
                const det = H11 * H22 - H12 * H12;
                const discriminant = trace * trace - 4 * det;
                
                if (discriminant < 0) {
                    // Complex eigenvalues - shouldn't happen for real symmetric matrix
                    return { eigenvalues: [], hasNegative: false, hasPositive: false };
                }
                
                const sqrtDisc = Math.sqrt(discriminant);
                const lambda1 = (trace + sqrtDisc) / 2;
                const lambda2 = (trace - sqrtDisc) / 2;
                
                const threshold = 1e-8; // Numerical tolerance
                
                return {
                    eigenvalues: [lambda1, lambda2],
                    hasNegative: lambda1 < -threshold || lambda2 < -threshold,
                    hasPositive: lambda1 > threshold || lambda2 > threshold,
                    condition: Math.abs(lambda1) > 1e-12 ? Math.abs(lambda1) / Math.max(Math.abs(lambda2), 1e-12) : Infinity,
                    hessianMatrix: [[H11, H12], [H12, H22]]
                };
            } catch (error) {
                return { eigenvalues: [], hasNegative: false, hasPositive: false };
            }
        }
        
        // Numerical differentiation for gradient calculation
        function numericalGradient(func, x, y, h = 1e-8) {
            const fx = func(x, y);
            const gradX = (func(x + h, y) - fx) / h;
            const gradY = (func(x, y + h) - fx) / h;
            return [gradX, gradY];
        }
        
        // Conjugate Gradient implementation with proper indefinite matrix detection
        function conjugateGradientOptimization(objectiveFunc, startX, startY, tolerance, maxIterations) {
            const history = [];
            let x = startX;
            let y = startY;
            
            // Initial gradient
            let [gx, gy] = numericalGradient(objectiveFunc, x, y);
            let gradientNorm = Math.sqrt(gx * gx + gy * gy);
            
            // Initial search direction (negative gradient)
            let dx = -gx;
            let dy = -gy;
            
            history.push({
                iteration: 0,
                x: x,
                y: y,
                fx: objectiveFunc(x, y),
                gradientNorm: gradientNorm,
                stepSize: 0,
                conjugate: false,
                status: 'Initial point'
            });
            
            // Early check for indefinite Hessian at starting point
            const initialHessian = estimateHessianEigenvalues(objectiveFunc, x, y);
            if (initialHessian.hasNegative && initialHessian.hasPositive) {
                history.push({
                    iteration: 1,
                    x: x,
                    y: y,
                    fx: objectiveFunc(x, y),
                    gradientNorm: gradientNorm,
                    stepSize: 'N/A',
                    status: 'DIVERGENCE: Indefinite Hessian detected at start (eigenvalues: [' + initialHessian.eigenvalues.map(x => x.toFixed(3)).join(', ') + '])',
                    conjugate: false
                });
                
                return {
                    history: history,
                    finalX: x,
                    finalY: y,
                    finalValue: objectiveFunc(x, y),
                    iterations: 1,
                    converged: false,
                    diverged: true,
                    saddle_point: true,
                    status: 'Diverged - Indefinite Hessian'
                };
            }
            
            let iteration = 1;
            let prevGx = gx, prevGy = gy;
            let divergenceDetected = false;
            let saddle_point_detected = false;
            
            while (gradientNorm > tolerance && iteration <= maxIterations && !divergenceDetected) {
                // Check curvature along current search direction
                const curvature = checkCurvature(objectiveFunc, x, y, dx, dy);
                
                console.log(`Iteration ${iteration}: Curvature = ${curvature}, Direction = [${dx.toFixed(6)}, ${dy.toFixed(6)}]`);
                
                if (curvature <= 1e-10) {
                    // Negative or zero curvature detected
                    const hessianInfo = estimateHessianEigenvalues(objectiveFunc, x, y);
                    history.push({
                        iteration: iteration,
                        x: x,
                        y: y,
                        fx: objectiveFunc(x, y),
                        gradientNorm: gradientNorm,
                        stepSize: 'N/A',
                        status: `DIVERGENCE: Negative curvature ${curvature.toFixed(8)} detected. Hessian eigenvalues: [${hessianInfo.eigenvalues.map(x => x.toFixed(3)).join(', ')}]`,
                        conjugate: false,
                        curvature: curvature
                    });
                    divergenceDetected = true;
                    break;
                }
                
                // Line search to find optimal step size
                const lineSearchResult = lineSearch(objectiveFunc, x, y, dx, dy);
                
                if (!lineSearchResult.success) {
                    history.push({
                        iteration: iteration,
                        x: x,
                        y: y,
                        fx: objectiveFunc(x, y),
                        gradientNorm: gradientNorm,
                        stepSize: 'N/A',
                        status: 'DIVERGENCE: Line search failed - unbounded direction',
                        conjugate: false
                    });
                    divergenceDetected = true;
                    break;
                }
                
                const stepSize = lineSearchResult.stepSize;
                
                // Check for excessive step size (indicates unbounded problem)
                if (stepSize > 1000) {
                    history.push({
                        iteration: iteration,
                        x: x,
                        y: y,
                        fx: objectiveFunc(x, y),
                        gradientNorm: gradientNorm,
                        stepSize: stepSize,
                        status: `DIVERGENCE: Unbounded problem (step size ${stepSize.toFixed(3)})`,
                        conjugate: false
                    });
                    divergenceDetected = true;
                    break;
                }
                
                // Update position
                const newX = x + stepSize * dx;
                const newY = y + stepSize * dy;
                
                // Check for NaN or infinite values
                if (!isFinite(newX) || !isFinite(newY)) {
                    history.push({
                        iteration: iteration,
                        x: x,
                        y: y,
                        fx: objectiveFunc(x, y),
                        gradientNorm: gradientNorm,
                        stepSize: stepSize,
                        status: 'DIVERGENCE: Non-finite coordinates',
                        conjugate: false
                    });
                    divergenceDetected = true;
                    break;
                }
                
                x = newX;
                y = newY;
                
                // Calculate new gradient
                const [newGx, newGy] = numericalGradient(objectiveFunc, x, y);
                const newGradientNorm = Math.sqrt(newGx * newGx + newGy * newGy);
                
                // Check for gradient explosion
                if (newGradientNorm > 1e10) {
                    history.push({
                        iteration: iteration,
                        x: x,
                        y: y,
                        fx: objectiveFunc(x, y),
                        gradientNorm: newGradientNorm,
                        stepSize: stepSize,
                        status: 'DIVERGENCE: Gradient explosion',
                        conjugate: false
                    });
                    divergenceDetected = true;
                    break;
                }
                
                // Check if we're at a saddle point
                if (newGradientNorm < tolerance) {
                    const hessianEigenvalues = estimateHessianEigenvalues(objectiveFunc, x, y);
                    if (hessianEigenvalues.hasNegative) {
                        saddle_point_detected = true;
                    }
                }
                
                // Calculate beta for conjugate direction (Polak-Ribière formula)
                const numerator = newGx * (newGx - prevGx) + newGy * (newGy - prevGy);
                const denominator = prevGx * prevGx + prevGy * prevGy;
                const beta = denominator > 1e-16 ? Math.max(0, numerator / denominator) : 0;
                
                // Update search direction
                dx = -newGx + beta * dx;
                dy = -newGy + beta * dy;
                
                gradientNorm = newGradientNorm;
                
                history.push({
                    iteration: iteration,
                    x: x,
                    y: y,
                    fx: objectiveFunc(x, y),
                    gradientNorm: gradientNorm,
                    stepSize: stepSize,
                    beta: beta,
                    conjugate: beta > 1e-10,
                    status: 'Normal',
                    curvature: curvature
                });
                
                prevGx = newGx;
                prevGy = newGy;
                iteration++;
            }
            
            let finalStatus = 'Unknown';
            if (divergenceDetected) {
                finalStatus = 'Diverged';
            } else if (saddle_point_detected) {
                finalStatus = 'Converged to saddle point';
            } else if (gradientNorm <= tolerance) {
                finalStatus = 'Converged to minimum';
            } else {
                finalStatus = 'Max iterations reached';
            }
            
            return {
                history: history,
                finalX: x,
                finalY: y,
                finalValue: objectiveFunc(x, y),
                iterations: iteration - 1,
                converged: gradientNorm <= tolerance && !divergenceDetected,
                diverged: divergenceDetected,
                saddle_point: saddle_point_detected,
                status: finalStatus
            };
        }
        
        // Robust line search using golden section with failure detection
        function lineSearch(func, x, y, dx, dy, maxStep = 10) {
            const phi = (1 + Math.sqrt(5)) / 2;
            let a = 0;
            
            // Initial function value
            const f0 = func(x, y);
            
            // Try to find upper bound - if function keeps decreasing, we may have unbounded problem
            let b = 0.1;
            let iterations = 0;
            const maxSearchIterations = 20;
            
            while (iterations < maxSearchIterations) {
                const fb = func(x + b * dx, y + b * dy);
                
                if (!isFinite(fb)) {
                    return { success: false, stepSize: 0 };
                }
                
                if (fb > f0 || b > maxStep) {
                    break; // Found upper bound or reached max step
                }
                
                b *= 2;
                iterations++;
                
                if (b > 1000) {
                    // Likely unbounded problem
                    return { success: false, stepSize: b };
                }
            }
            
            if (b > maxStep) b = maxStep;
            
            // Golden section search
            let c = b - (b - a) / phi;
            let d = a + (b - a) / phi;
            
            for (let i = 0; i < 20; i++) {
                const fc = func(x + c * dx, y + c * dy);
                const fd = func(x + d * dx, y + d * dy);
                
                if (!isFinite(fc) || !isFinite(fd)) {
                    return { success: false, stepSize: 0 };
                }
                
                if (fc < fd) {
                    b = d;
                } else {
                    a = c;
                }
                
                c = b - (b - a) / phi;
                d = a + (b - a) / phi;
                
                if (Math.abs(b - a) < 1e-6) break;
            }
            
            const finalStep = (a + b) / 2;
            return { 
                success: true, 
                stepSize: finalStep
            };
        }
        
        function loadExample(type) {
            const examples = {
                'quadratic2d': {
                    func: 'x^2 + y^2',
                    x: 3, y: 2,
                    description: 'Convex quadratic - should converge in 2 iterations'
                },
                'quadratic3d': {
                    func: '2*x^2 + y^2 + x*y',
                    x: 2, y: 3,
                    description: 'Convex quadratic with coupling - should converge quickly'
                },
                'saddlepoint': {
                    func: 'x^2 - y^2',
                    x: 1, y: 1,
                    description: 'Indefinite quadratic (saddle point) - should diverge!'
                },
                'rosenbrock': {
                    func: '(1-x)^2 + 100*(y-x^2)^2',
                    x: -1, y: 1,
                    description: 'Non-convex but has unique minimum'
                },
                'beale': {
                    func: '(1.5 - x + x*y)^2 + (2.25 - x + x*y^2)^2 + (2.625 - x + x*y^3)^2',
                    x: 1, y: 1,
                    description: 'Complex non-convex function'
                },
                'himmelblau': {
                    func: '(x^2 + y - 11)^2 + (x + y^2 - 7)^2',
                    x: 0, y: 0,
                    description: 'Multiple minima function'
                }
            };
            
            const example = examples[type];
            document.getElementById('functionInput').value = example.func;
            document.getElementById('startX').value = example.x;
            document.getElementById('startY').value = example.y;
        }
        
        function optimizeFunction() {
            try {
                const funcStr = document.getElementById('functionInput').value;
                const startX = parseFloat(document.getElementById('startX').value);
                const startY = parseFloat(document.getElementById('startY').value);
                const tolerance = parseFloat(document.getElementById('tolerance').value);
                const maxIter = parseInt(document.getElementById('maxIter').value);
                
                // Parse and compile the function
                const expr = math.parse(funcStr);
                const compiled = expr.compile();
                
                const objectiveFunc = (x, y) => {
                    try {
                        return compiled.evaluate({x: x, y: y});
                    } catch (e) {
                        return Infinity;
                    }
                };
                
                // Test the function
                const testValue = objectiveFunc(startX, startY);
                if (!isFinite(testValue)) {
                    throw new Error('Invalid function or starting point');
                }
                
                // Run optimization
                const result = conjugateGradientOptimization(objectiveFunc, startX, startY, tolerance, maxIter);
                optimizationHistory = result.history;
                
                displayResults(result, objectiveFunc, funcStr);
                plotOptimization(objectiveFunc, result.history, funcStr);
                
            } catch (error) {
                document.getElementById('results').innerHTML = `
                    <div class="error">
                        <strong>Error:</strong> ${error.message}<br>
                        Please check your function syntax. Use 'x' and 'y' as variables.
                        <br><br>Examples: x^2 + y^2, sin(x)*cos(y), (x-1)^2 + (y-2)^2
                    </div>
                `;
                document.getElementById('results').style.display = 'block';
            }
        }
        
        function displayResults(result, objectiveFunc, funcStr) {
            const dimensionality = 2; // We're working in 2D
            const theoreticalMaxIter = dimensionality;
            
            // Analyze the Hessian at the final point
            const hessianInfo = estimateHessianEigenvalues(objectiveFunc, result.finalX, result.finalY);
            
            let convergenceHtml = `
                <div class="convergence-info">
                    <h4>🎯 Convergence Analysis</h4>
                    <p><strong>Function:</strong> f(x,y) = ${funcStr}</p>
            `;
            
            // Status-based coloring and messaging
            if (result.diverged) {
                convergenceHtml += `
                    <p><strong>Status:</strong> <span style="color: #e53e3e; font-weight: bold;">❌ DIVERGED</span></p>
                    <p><strong>Reason:</strong> ${result.status}</p>
                    <div style="background: #fed7d7; padding: 10px; border-radius: 5px; margin: 10px 0; border-left: 3px solid #e53e3e;">
                        <strong>⚠️ Divergence Detected!</strong><br>
                        CG method failed because the function is not convex or has indefinite Hessian.
                        This is expected behavior for functions like x²-y² (saddle points).
                    </div>
                `;
            } else if (result.saddle_point) {
                convergenceHtml += `
                    <p><strong>Status:</strong> <span style="color: #d69e2e; font-weight: bold;">⚠️ SADDLE POINT</span></p>
                    <div style="background: #fef5e7; padding: 10px; border-radius: 5px; margin: 10px 0; border-left: 3px solid #d69e2e;">
                        <strong>⚠️ Converged to Saddle Point!</strong><br>
                        The algorithm found a critical point, but it's a saddle point (not a minimum).
                    </div>
                `;
            } else if (result.converged) {
                convergenceHtml += `<p><strong>Status:</strong> <span style="color: #38a169; font-weight: bold;">✅ CONVERGED</span></p>`;
            } else {
                convergenceHtml += `<p><strong>Status:</strong> <span style="color: #d69e2e; font-weight: bold;">⏰ MAX ITERATIONS</span></p>`;
            }
            
            convergenceHtml += `
                    <p><strong>Iterations:</strong> ${result.iterations} / ${parseInt(document.getElementById('maxIter').value)}</p>
                    <p><strong>Final Point:</strong> (${result.finalX.toFixed(6)}, ${result.finalY.toFixed(6)})</p>
                    <p><strong>Final Value:</strong> ${result.finalValue.toFixed(8)}</p>
                    <p><strong>Final Gradient Norm:</strong> ${result.history[result.history.length-1].gradientNorm.toFixed(8)}</p>
            `;
            
            // Hessian eigenvalue analysis
            if (hessianInfo.eigenvalues.length > 0) {
                convergenceHtml += `
                    <p><strong>Hessian Eigenvalues:</strong> [${hessianInfo.eigenvalues.map(x => x.toFixed(4)).join(', ')}]</p>
                `;
                
                if (hessianInfo.hasNegative && hessianInfo.hasPositive) {
                    convergenceHtml += `
                        <div style="background: #fed7d7; padding: 10px; border-radius: 5px; margin: 10px 0; border-left: 3px solid #e53e3e;">
                            <strong>🎯 Indefinite Hessian Detected!</strong><br>
                            Mixed positive/negative eigenvalues indicate a saddle point. CG is not suitable for such functions.
                        </div>
                    `;
                } else if (hessianInfo.hasNegative) {
                    convergenceHtml += `
                        <div style="background: #fed7d7; padding: 10px; border-radius: 5px; margin: 10px 0; border-left: 3px solid #e53e3e;">
                            <strong>🎯 Negative Definite Hessian!</strong><br>
                            All eigenvalues are negative - this is a maximum, not minimum!
                        </div>
                    `;
                } else if (hessianInfo.hasPositive) {
                    convergenceHtml += `
                        <div style="background: #e6fffa; padding: 10px; border-radius: 5px; margin: 10px 0; border-left: 3px solid #38b2ac;">
                            <strong>✅ Positive Definite Hessian!</strong><br>
                            All eigenvalues are positive - this confirms a local minimum.
                        </div>
                    `;
                }
            }
            
            // Check if function appears to be quadratic
            const isQuadratic = checkIfQuadratic(funcStr);
            if (isQuadratic && !result.diverged) {
                convergenceHtml += `
                    <div style="background: #e6fffa; padding: 10px; border-radius: 5px; margin: 10px 0; border-left: 3px solid #38b2ac;">
                        <strong>📈 Quadratic Function Detected!</strong><br>
                        For convex quadratic functions, CG guarantees convergence in ≤ ${dimensionality} iterations.<br>
                        Your result: ${result.iterations} iterations ${result.iterations <= dimensionality ? '✅' : '⚠️'}
                    </div>
                `;
            }
            
            convergenceHtml += '</div>';
            
            // Create iteration table with status information
            let tableHtml = `
                <table class="iteration-table">
                    <thead>
                        <tr>
                            <th>Iteration</th>
                            <th>x</th>
                            <th>y</th>
                            <th>f(x,y)</th>
                            <th>||∇f||</th>
                            <th>Step Size</th>
                            <th>Curvature</th>
                            <th>β (Beta)</th>
                            <th>Conjugate</th>
                            <th>Status</th>
                        </tr>
                    </thead>
                    <tbody>
            `;
            
            result.history.forEach(iter => {
                const statusColor = iter.status && iter.status.includes('DIVERGENCE') ? 'color: #e53e3e; font-weight: bold;' : '';
                const curvatureColor = iter.curvature !== undefined && iter.curvature <= 0 ? 'color: #e53e3e; font-weight: bold;' : '';
                tableHtml += `
                    <tr>
                        <td>${iter.iteration}</td>
                        <td>${iter.x.toFixed(6)}</td>
                        <td>${iter.y.toFixed(6)}</td>
                        <td>${iter.fx.toFixed(8)}</td>
                        <td>${iter.gradientNorm.toFixed(8)}</td>
                        <td>${typeof iter.stepSize === 'number' ? iter.stepSize.toFixed(6) : iter.stepSize || '-'}</td>
                        <td style="${curvatureColor}">${iter.curvature !== undefined ? iter.curvature.toFixed(8) : '-'}</td>
                        <td>${iter.beta ? iter.beta.toFixed(6) : '-'}</td>
                        <td>${iter.conjugate ? '✅' : '➡️'}</td>
                        <td style="${statusColor}">${iter.status || 'Normal'}</td>
                    </tr>
                `;
            });
            
            tableHtml += '</tbody></table>';
            
            document.getElementById('convergenceInfo').innerHTML = convergenceHtml;
            document.getElementById('iterationTable').innerHTML = tableHtml;
            document.getElementById('results').style.display = 'block';
        }
        
        function checkIfQuadratic(funcStr) {
            // Simple heuristic to check if function might be quadratic
            const quadraticPatterns = [
                /x\^2/, /y\^2/, /x\*y/, 
                /x\^2\s*[\+\-]/, /y\^2\s*[\+\-]/,
                /^\s*[\d\.\+\-\*\s]*x\^2[\d\.\+\-\*\s]*y\^2[\d\.\+\-\*\s]*$/,
                /^\s*[\d\.\+\-\*\s]*x\^2[\d\.\+\-\*\s]*$/,
                /^\s*[\d\.\+\-\*\s]*y\^2[\d\.\+\-\*\s]*$/
            ];
            
            const nonQuadraticPatterns = [
                /sin|cos|tan|exp|log|sqrt/,
                /x\^[3-9]/, /y\^[3-9]/,
                /\^[3-9]/
            ];
            
            // Check for non-quadratic patterns first
            for (let pattern of nonQuadraticPatterns) {
                if (pattern.test(funcStr)) return false;
            }
            
            // Check for quadratic patterns
            for (let pattern of quadraticPatterns) {
                if (pattern.test(funcStr)) return true;
            }
            
            return false;
        }
        
        function plotOptimization(objectiveFunc, history, funcStr) {
            // Create contour plot data
            const xMin = Math.min(...history.map(h => h.x)) - 1;
            const xMax = Math.max(...history.map(h => h.x)) + 1;
            const yMin = Math.min(...history.map(h => h.y)) - 1;
            const yMax = Math.max(...history.map(h => h.y)) + 1;
            
            const resolution = 50;
            const xStep = (xMax - xMin) / resolution;
            const yStep = (yMax - yMin) / resolution;
            
            const x = [], y = [], z = [];
            for (let i = 0; i <= resolution; i++) {
                x.push(xMin + i * xStep);
                y.push(yMin + i * yStep);
            }
            
            for (let i = 0; i <= resolution; i++) {
                const zRow = [];
                for (let j = 0; j <= resolution; j++) {
                    const val = objectiveFunc(x[j], y[i]);
                    zRow.push(isFinite(val) ? val : null);
                }
                z.push(zRow);
            }
            
            // Optimization path
            const pathX = history.map(h => h.x);
            const pathY = history.map(h => h.y);
            
            const contourTrace = {
                x: x,
                y: y,
                z: z,
                type: 'contour',
                colorscale: 'Viridis',
                name: 'Function Contours',
                line: { width: 1 },
                contours: {
                    coloring: 'lines'
                }
            };
            
            const pathTrace = {
                x: pathX,
                y: pathY,
                mode: 'lines+markers',
                type: 'scatter',
                name: 'CG Path',
                line: { color: 'red', width: 3 },
                marker: { 
                    color: 'red', 
                    size: 8,
                    symbol: 'circle'
                }
            };
            
            const startTrace = {
                x: [pathX[0]],
                y: [pathY[0]],
                mode: 'markers',
                type: 'scatter',
                name: 'Start',
                marker: { 
                    color: 'green', 
                    size: 12,
                    symbol: 'star'
                }
            };
            
            const endTrace = {
                x: [pathX[pathX.length - 1]],
                y: [pathY[pathY.length - 1]],
                mode: 'markers',
                type: 'scatter',
                name: 'End',
                marker: { 
                    color: 'blue', 
                    size: 12,
                    symbol: 'diamond'
                }
            };
            
            const layout = {
                title: `Conjugate Gradient Optimization: ${funcStr}`,
                xaxis: { title: 'x' },
                yaxis: { title: 'y' },
                showlegend: true,
                width: 800,
                height: 600
            };
            
            Plotly.newPlot('plotContainer', [contourTrace, pathTrace, startTrace, endTrace], layout);
            
            // Create convergence plot
            createConvergencePlot(history);
        }
        
        function createConvergencePlot(history) {
            const iterations = history.map(h => h.iteration);
            const functionValues = history.map(h => h.fx);
            const gradientNorms = history.map(h => h.gradientNorm);
            
            const trace1 = {
                x: iterations,
                y: functionValues,
                mode: 'lines+markers',
                name: 'Function Value',
                yaxis: 'y1',
                line: { color: 'blue' }
            };
            
            const trace2 = {
                x: iterations,
                y: gradientNorms,
                mode: 'lines+markers',
                name: 'Gradient Norm',
                yaxis: 'y2',
                line: { color: 'red' }
            };
            
            const layout = {
                title: 'Convergence Analysis',
                xaxis: { title: 'Iteration' },
                yaxis: { 
                    title: 'Function Value',
                    side: 'left',
                    color: 'blue'
                },
                yaxis2: {
                    title: 'Gradient Norm',
                    side: 'right',
                    overlaying: 'y',
                    color: 'red',
                    type: 'log'
                },
                width: 800,
                height: 400
            };
            
            const convergenceDiv = document.createElement('div');
            convergenceDiv.id = 'convergencePlot';
            document.getElementById('plotContainer').appendChild(convergenceDiv);
            
            Plotly.newPlot('convergencePlot', [trace1, trace2], layout);
        }
        
        function clearResults() {
            document.getElementById('results').style.display = 'none';
            optimizationHistory = [];
        }
        
        // Load default example on page load
        window.onload = function() {
            loadExample('quadratic2d');
        };