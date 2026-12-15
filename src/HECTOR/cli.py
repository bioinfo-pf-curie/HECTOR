import click

from HECTOR.features_selection import main as features_selection_main
from HECTOR.info import main as info_main
from HECTOR.predict import main as predict_main
from HECTOR.train import main as train_main


@click.group()
def cli():
    """Command-line interface for HECTOR."""
    pass

#======================================
#========== Train Definition ==========
#======================================

@cli.command()
@click.option(
    '--config', '-c',
    required=True,
    type=click.Path(exists=True),
    help='Path to the YAML configuration file'
)
def train(config):
    """Launches model training with the given configuration."""
    train_main(config)

#========================================
#========== Predict Definition ==========
#========================================

@cli.command()
@click.option(
    '--input-path', '-i',
    required=True,
    type=click.Path(exists=True),
    help='Path to the CSV file with features to predict'
)
@click.option(
    '--metadata', '-d',
    required=False,
    type=click.Path(exists=True),
    help='Path to the CSV file with metadata'
)
@click.option(
    '--model', '-m',
    required=True,
    type=click.Path(exists=True),
    help="Path to the trained model file"
)
@click.option(
    '--output-dir', '-o',
    required=True,
    type=click.Path(),
    help='Directory where prediction results will be written'
)
def predict(input_path, metadata, model, output_dir):
    """
    Performs predictions and generates a CSV with the results.
    """
    predict_main(
        input_path=input_path,
        metadata=metadata,
        model=model,
        output_dir=output_dir
    )

#==================================================
#========== Feature selection Definition ==========
#==================================================

@cli.command()
@click.option(
    '--xpath', '-x',
    required=True,
    type=click.Path(exists=True),
    help='Path to the CSV file with features to analyze'
)
@click.option(
    '--ypath', '-y',
    required=True,
    type=click.Path(exists=True),
    help='Path to the CSV file with labels'
)
@click.option(
    '--on', '-o',
    required=False,
    type=click.Choice(['label', 'family']),
    default='label',
    help="Column to use from the labels file ('label' or 'family')"
)
def featureselection(xpath, ypath, on):
    """
    Performs feature selection and outputs the selected features.
    """
    features_selection_main(
        xpath=xpath,
        ypath=ypath,
        on=on
    )

#====================================
#========== Info Definition ==========
#====================================

@cli.command()
@click.option(
    '--model', '-m',
    required=True,
    type=click.Path(exists=True),
    help="Path to the trained model file (or directory containing my-model.skops)"
)
def modelinfo(model):
    """
    Displays information about a trained model.
    """
    info_main(model=model)

#=====================================
#========== Main Definition ==========
#=====================================

if __name__ == '__main__':
    # Entry point for the CLI
    cli()
