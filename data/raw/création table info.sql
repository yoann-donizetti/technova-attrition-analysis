CREATE TABLE IF NOT EXISTS eval (
    eval_number TEXT PRIMARY KEY,
    satisfaction_employee_environnement INT,
    note_evaluation_precedente INT,
    niveau_hierarchique_poste INT,
    satisfaction_employee_nature_travail INT,
    satisfaction_employee_equipe INT,
    satisfaction_employee_equilibre_pro_perso INT,
    note_evaluation_actuelle INT,
    heure_supplementaires TEXT,
    augmentation_salaire_precedente TEXT
);