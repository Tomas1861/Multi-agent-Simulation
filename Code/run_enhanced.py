import os
os.environ['TZ'] = 'Asia/Shanghai'
import argparse
import time
import json
import os
from datetime import datetime

import random

from config_enhanced import CONFIG
random.seed(CONFIG.get('seed', 42))

from llm import create_LLM
from recorder import Recorder
from simulator_enhanced import Simulator
from utils_enhanced import CheckPoint, update_config


def run(load_checkpoint=False, analyze_results=True):
    """Run the simulation. Set load_checkpoint to resume a saved run and analyze_results to analyze the resulting data."""

    print('=== Starting the enhanced TrendSim simulator ===')
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Configuration: {CONFIG['simulation_config']['degree']} attack intensity, {CONFIG['simulation_config']['baseline']} baseline")

    output_dirs = [
        CONFIG['data_path']['analysis_output'],
        os.path.dirname(CONFIG['data_path']['record']),
        os.path.dirname(CONFIG['data_path']['save_checkpoint'])
    ]
    for dir_path in output_dirs:
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path)

    if not load_checkpoint:
        print('\nInitializing a new simulation...')

        recorder = Recorder(CONFIG)
        recorder.add_record('META', {
            'configuration': CONFIG,
            'start_time': datetime.now().isoformat(),
            'version': 'enhanced_v1.0'
        })

        st = time.time()

        print('Initializing the language model...')
        llm = create_LLM(CONFIG)

        checkpoint = CheckPoint(CONFIG, st)

        print('Creating the simulation environment...')
        simulator = Simulator(CONFIG, llm, recorder, checkpoint)

        print(f'\nSimulation parameters:')
        print(f'- User agents: {len(simulator.agents)}')
        print(f"- Attackers: {len([a for a in simulator.agents if a.type != 'normal'])}")
        print(f'- Intervention agents: {len(simulator.intervention_agents)}')
        print(f"- Simulation interval: {CONFIG['time_config']['start_time']} to {CONFIG['time_config']['end_time']}")

        print('\nStarting the simulation...')
        simulator.run()

        ed = time.time()
        total_time = ed - st

        print(f'\nSimulation completed in {total_time:.2f} seconds.')

        recorder.add_record('META', {
            'simulation_total_time': total_time,
            'llm_backend': type(llm).__name__,
            'api_fallback_responses': getattr(llm, 'fallback_count', 0),
            'mock_responses': getattr(llm, 'response_count', 0),
            'end_time': datetime.now().isoformat()
        })

        recorder.write_prompt_level()

        analysis_data = simulator.get_analysis_data()
        analysis_data['summary'] = simulator.generate_summary_report()

    else:
        print('\nRestoring the simulation from a checkpoint...')
        
        checkpoint = CheckPoint(CONFIG, None)
        if not checkpoint.load_checkpoint():
            print('Checkpoint could not be loaded. Starting a new run.')
            recorder = Recorder(CONFIG)
            recorder.add_record('META', {
                'configuration': CONFIG,
                'start_time': datetime.now().isoformat(),
                'version': 'enhanced_v1.0',
                'note': 'Checkpoint load failed; initialized a fresh run'
            })
            st = time.time()
            llm = create_LLM(CONFIG)
            checkpoint = CheckPoint(CONFIG, st)
            simulator = Simulator(CONFIG, llm, recorder, checkpoint)
        else:
            simulator = checkpoint.simulator
            if simulator is None:
                raise ValueError('The checkpoint contains no valid simulator.')
            recorder = simulator.recorder

        print('Continuing the simulation...')
        simulator.run()

        recorder.add_record('META', {
            'simulation_total_time': '[CHECKPOINT]',
            'checkpoint_resume': datetime.now().isoformat()
        })
        recorder.write_prompt_level()

        analysis_data = simulator.get_analysis_data()
        analysis_data['summary'] = simulator.generate_summary_report()

    if analyze_results:
        from analysis_module import SimulationAnalyzer

        print('\n=== Analyzing simulation results ===')
        analyzer = SimulationAnalyzer(CONFIG)

        try:
            report = analyzer.analyze_simulation_results(analysis_data)

            print('\n=== Summary ===')
            print(f"Peak anger: {report['summary']['emotion_peaks']['max_anger']:.2%}")
            print(f"Peak anxiety: {report['summary']['emotion_peaks']['max_anxiety']:.2%}")
            print(f"Mean trust: {report['summary']['emotion_peaks']['avg_trust']:.2%}")
            print(f"Contagion events: {report['summary']['contagion']['total_events']}")

            if 'intervention' in report['summary'] and report['summary']['intervention']:
                print(f'\nIntervention outcomes:')
                print(f"- Anger reduction (follow-up window): {report['summary']['intervention'].get('anger_reduction_percentage', 0):.1f}%")
                print(f"- Anger reduction during intervention: {report['summary']['intervention'].get('intervention_phase_anger_reduction_percentage', 0):.1f}%")
                print(f"- Intervention comments: {report['summary']['intervention'].get('intervention_comments', 0)}")
                print(f"- Filtered comments: {report['summary']['intervention'].get('filtered_comments', 0)}")

            print(f"\nAnalysis report saved to: {CONFIG['data_path']['analysis_output']}")

        except Exception as e:
            print(f'Analysis failed: {e}')
            import traceback
            traceback.print_exc()

    print('\n=== Simulation and analysis complete ===')


def batch_run(experiment_configs):
    """Run a sequence of experiment_configs, each containing the parameter overrides for one comparison."""
    results = []

    for i, exp_config in enumerate(experiment_configs):
        print(f"\n\n{'=' * 50}")
        print(f'Experiment {i + 1}/{len(experiment_configs)}')
        print(f"{'=' * 50}")

        global CONFIG
        for key, value in exp_config.items():
            if '.' in key:
                parts = key.split('.')
                current = CONFIG
                for part in parts[:-1]:
                    current = current[part]
                current[parts[-1]] = value
            else:
                CONFIG[key] = value

        exp_name = f"exp_{i + 1}_{exp_config.get('name', 'unnamed')}"
        CONFIG['data_path']['record'] = f'output/{exp_name}/record.json'
        CONFIG['data_path']['analysis_output'] = f'output/{exp_name}/analysis/'

        try:
            run(load_checkpoint=False, analyze_results=True)
            results.append({
                'experiment': exp_name,
                'config': exp_config,
                'status': 'success'
            })
        except Exception as e:
            print(f'Experiment {exp_name} failed: {e}')
            results.append({
                'experiment': exp_name,
                'config': exp_config,
                'status': 'failed',
                'error': str(e)
            })

    with open('output/batch_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nBatch complete. Successful experiments: {sum((1 for r in results if r['status'] == 'success'))}/{len(results)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run the enhanced TrendSim simulator')

    parser.add_argument('--checkpoint', action='store_true',
                        help='Resume from a checkpoint')
    parser.add_argument('--no-analysis', action='store_true',
                        help='Skip the post-simulation analysis')

    parser.add_argument('--degree', choices=['mild', 'medium', 'severe'],
                        help='Attack intensity')
    parser.add_argument('--baseline', choices=['clean', 'full'],
                        help='Baseline configuration')
    parser.add_argument('--intervention', choices=['none', 'rumor', 'emotion', 'rational', 'all'],
                        help='Intervention type')
    parser.add_argument('--defense-time', type=float,
                        help='Defense trigger time as a fraction of the run (0 to 1)')

    parser.add_argument('--batch', action='store_true',
                        help='Run the batch experiments')

    args, extra_args = parser.parse_known_args()

    if args.degree:
        CONFIG['simulation_config']['degree'] = args.degree
    if args.baseline:
        CONFIG['simulation_config']['baseline'] = args.baseline

    if args.intervention:
        if args.intervention == 'none':
            CONFIG['intervention']['rumor_refutation']['enabled'] = False
            CONFIG['intervention']['emotion_soothing']['enabled'] = False
            CONFIG['intervention']['rational_guidance']['enabled'] = False
        elif args.intervention == 'rumor':
            CONFIG['intervention']['rumor_refutation']['enabled'] = True
            CONFIG['intervention']['emotion_soothing']['enabled'] = False
            CONFIG['intervention']['rational_guidance']['enabled'] = False
        elif args.intervention == 'emotion':
            CONFIG['intervention']['rumor_refutation']['enabled'] = False
            CONFIG['intervention']['emotion_soothing']['enabled'] = True
            CONFIG['intervention']['rational_guidance']['enabled'] = False
        elif args.intervention == 'rational':
            CONFIG['intervention']['rumor_refutation']['enabled'] = False
            CONFIG['intervention']['emotion_soothing']['enabled'] = False
            CONFIG['intervention']['rational_guidance']['enabled'] = True
        elif args.intervention == 'all':
            CONFIG['intervention']['rumor_refutation']['enabled'] = True
            CONFIG['intervention']['emotion_soothing']['enabled'] = True
            CONFIG['intervention']['rational_guidance']['enabled'] = True

    if args.defense_time is not None:
        CONFIG['intervention']['comment_poisoning_detect']['split_time'] = args.defense_time

    CONFIG = update_config(CONFIG, extra_args)
    if args.batch:
        experiments = [
            {'name': 'baseline_mild', 'simulation_config.degree': 'mild',
             'intervention.rumor_refutation.enabled': False},
            {'name': 'baseline_medium', 'simulation_config.degree': 'medium',
             'intervention.rumor_refutation.enabled': False},
            {'name': 'baseline_severe', 'simulation_config.degree': 'severe',
             'intervention.rumor_refutation.enabled': False},
            {'name': 'intervention_mild', 'simulation_config.degree': 'mild',
             'intervention.rumor_refutation.enabled': True},
            {'name': 'intervention_medium', 'simulation_config.degree': 'medium',
             'intervention.rumor_refutation.enabled': True},
            {'name': 'intervention_severe', 'simulation_config.degree': 'severe',
             'intervention.rumor_refutation.enabled': True},
        ]
        batch_run(experiments)
    else:
        run(load_checkpoint=args.checkpoint,
            analyze_results=not args.no_analysis)
