Running ERT
===========

Graphical user interface (GUI)
------------------------------

.. argparse::
   :module: ert.__main__
   :func: get_ert_parser
   :prog: ert
   :path: gui

The Distribution plot shows ``<no data>`` when a selected ensemble has no data
for the parameter. When multiple ensembles are selected, ensembles with data
are still plotted, and ensembles without data are labeled in the legend and
individual-points rows.

.. _one_gui_per_storage:

One GUI per storage folder
~~~~~~~~~~~~~~~~~~~~~~~~~~

Only one ERT GUI can use a storage folder, set by :ref:`ENSPATH <enspath>`, at
a time. This also applies to different configuration files that share an
ENSPATH. For example, ``poly.ert`` and ``poly_new.ert`` in the same folder share
the default storage folder ``storage`` when neither sets ENSPATH. While
``ert gui poly.ert`` is open, running

.. code-block:: shell

   ert gui poly_new.ert

prints an error and exits without opening a window:

.. code-block:: text

   Error: Server already running for project at /home/alice/poly_example/storage: another process holds the lock file /home/alice/poly_example/storage/ert_server.lock (created by user alice)
   Cannot connect to storage service because it is already running.

Close the open ERT GUI before you start ERT again with a configuration that
uses the same storage folder. To have both GUIs open at the same time, set a
different ENSPATH in one of the configuration files.

ERT deletes the lock file when it closes, so the user named in the message is
normally the user whose ERT is using the storage folder.

Lock files left after a crash
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An ERT process that crashes or is killed can leave its lock file behind. ERT
can normally reuse this file, but if it belongs to another user and you cannot
write to it, ERT stops with a permission error naming the file and its creator.
Contact the named user if you need help checking or removing the file.

.. warning::

   Before deleting a lock file, confirm that no ERT process is using the
   storage folder, including processes started by other users or on other
   machines. Deleting a lock file while it is in use can allow multiple ERT
   processes to use the same storage folder at once.

.. _experiment_names:

Experiment names
~~~~~~~~~~~~~~~~

An experiment name does not have to be unique. If there already is an
experiment with the same name, ERT adds a number to the name of the new
experiment. The existing experiment is not changed or overwritten.

For example, running three experiments named ``my_experiment`` gives the
experiments ``my_experiment``, ``my_experiment_0`` and ``my_experiment_1``.

Multiple data assimilation run from a prior ensemble is an exception. The
experiment is always named ``Run from <prior ensemble>``.

Command line interface (CLI)
----------------------------

The following sub commands can be used in order to use ERT's command line interface.
Note that different sub commands may require different additional arguments.

Test run
~~~~~~~~

.. argparse::
   :module: ert.__main__
   :func: get_ert_parser
   :prog: ert
   :path: test_run

Ensemble experiment
~~~~~~~~~~~~~~~~~~~

.. argparse::
   :module: ert.__main__
   :func: get_ert_parser
   :prog: ert
   :path: ensemble_experiment

ES MDA
~~~~~~

.. argparse::
   :module: ert.__main__
   :func: get_ert_parser
   :prog: ert
   :path: es_mda

Workflow
~~~~~~~~

.. argparse::
   :module: ert.__main__
   :func: get_ert_parser
   :prog: ert
   :path: workflow

Auth
~~~~

Log in or out with the auth provider installed by a plugin, see
:doc:`../getting_started/howto/plugin_system`. Fails if no auth provider is installed.
If the auth provider fails, its error message is shown and the full traceback is
written to the log.

.. argparse::
   :module: ert.__main__
   :func: get_ert_parser
   :prog: ert
   :path: auth
