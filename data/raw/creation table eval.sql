
CREATE TABLE eval (
    satisfaction_employee_environnement INT,
    note_evaluation_precedente INT,
    niveau_hierarchique_poste INT,
    satisfaction_employee_nature_travail INT,
    satisfaction_employee_equipe INT,
    satisfaction_employee_equilibre_pro_perso INT,
    eval_number TEXT PRIMARY KEY,
    note_evaluation_actuelle INT,
    heure_supplementaires TEXT,
    augementation_salaire_precedente TEXT
);